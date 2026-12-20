//! 아핀 변환, 전단(shear), Paeth 3-pass 임의 각도 회전, 자동 기울기 보정(deskew), 투시·쌍선형 왜곡을 제공합니다.
//!
//! 역매핑 계수(`InverseMap`)와 회전 계획(`RotatePlan`)은 CPU와 CUDA 백엔드가 공통으로 사용합니다.

use rayon::prelude::*;

use crate::cache::CacheView;
use crate::error::{Error, Result};
use crate::geometry::AffineMatrix;
use crate::image::Image;
use crate::quantum::{QUANTUM_RANGE_F64, Quantum};
use crate::transform::{integral_rotate_image, integral_rotate_image_single};

/// `distort_image`에서 지원하는 기하 왜곡 방식입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DistortMethod {
    AffineProjection,
    Affine,
    ScaleRotateTranslate,
    PerspectiveProjection,
    Perspective,
    BilinearForward,
    BilinearReverse,
}

struct BilinearScratch {
    p00: Vec<Quantum>,
    p10: Vec<Quantum>,
    p01: Vec<Quantum>,
    p11: Vec<Quantum>,
}

impl BilinearScratch {
    fn new(ch: usize) -> Self {
        Self {
            p00: vec![0.0; ch],
            p10: vec![0.0; ch],
            p01: vec![0.0; ch],
            p11: vec![0.0; ch],
        }
    }

    fn sample(&mut self, view: &CacheView<'_>, x: f64, y: f64, out: &mut [Quantum]) -> Result<()> {
        let x0 = x.floor() as isize;
        let y0 = y.floor() as isize;
        let fx = x - x0 as f64;
        let fy = y - y0 as f64;

        view.get_virtual_pixel(x0, y0, &mut self.p00)?;
        view.get_virtual_pixel(x0 + 1, y0, &mut self.p10)?;
        view.get_virtual_pixel(x0, y0 + 1, &mut self.p01)?;
        view.get_virtual_pixel(x0 + 1, y0 + 1, &mut self.p11)?;

        let w00 = (1.0 - fx) * (1.0 - fy);
        let w10 = fx * (1.0 - fy);
        let w01 = (1.0 - fx) * fy;
        let w11 = fx * fy;
        for (c, slot) in out.iter_mut().enumerate() {
            let v = w00 * f64::from(self.p00[c])
                + w10 * f64::from(self.p10[c])
                + w01 * f64::from(self.p01[c])
                + w11 * f64::from(self.p11[c]);
            *slot = v.clamp(0.0, QUANTUM_RANGE_F64) as Quantum;
        }
        Ok(())
    }
}

/// Destination-to-source coordinate mapping shared by the CPU and CUDA renderers.
#[derive(Debug, Clone, Copy)]
pub(crate) enum InverseMap {
    Affine {
        inv: AffineMatrix,
        off_x: f64,
        off_y: f64,
    },
    ProjectiveGuarded([f64; 9]),
    Perspective([f64; 8]),
    BilinearReverse {
        cx: [f64; 4],
        cy: [f64; 4],
    },
    BilinearForward {
        fx: [f64; 4],
        fy: [f64; 4],
    },
    Scale {
        sx: f64,
        sy: f64,
    },
}

impl InverseMap {
    #[inline]
    pub(crate) fn apply(&self, dx: f64, dy: f64) -> (f64, f64) {
        match self {
            Self::Affine { inv, off_x, off_y } => {
                let px = dx + off_x;
                let py = dy + off_y;
                (
                    inv.sx * px + inv.ry * py + inv.tx,
                    inv.rx * px + inv.sy * py + inv.ty,
                )
            }
            Self::ProjectiveGuarded(inv) => {
                let denom = inv[6] * dx + inv[7] * dy + inv[8];
                if denom.abs() > 1.0e-12 {
                    (
                        (inv[0] * dx + inv[1] * dy + inv[2]) / denom,
                        (inv[3] * dx + inv[4] * dy + inv[5]) / denom,
                    )
                } else {
                    (-1.0, -1.0)
                }
            }
            Self::Perspective(c) => {
                let denom = c[6] * dx + c[7] * dy + 1.0;
                (
                    (c[0] * dx + c[1] * dy + c[2]) / denom,
                    (c[3] * dx + c[4] * dy + c[5]) / denom,
                )
            }
            Self::BilinearReverse { cx, cy } => (
                cx[0] * dx + cx[1] * dy + cx[2] * dx * dy + cx[3],
                cy[0] * dx + cy[1] * dy + cy[2] * dx * dy + cy[3],
            ),
            Self::BilinearForward { fx, fy } => {
                // Invert the forward bilinear mapping per pixel via Newton-Raphson.
                let (mut sx, mut sy) = (dx, dy);
                for _ in 0..8 {
                    let rx = fx[0] * sx + fx[1] * sy + fx[2] * sx * sy + fx[3] - dx;
                    let ry = fy[0] * sx + fy[1] * sy + fy[2] * sx * sy + fy[3] - dy;
                    if rx.abs() < 1.0e-7 && ry.abs() < 1.0e-7 {
                        break;
                    }
                    let j00 = fx[0] + fx[2] * sy;
                    let j01 = fx[1] + fx[2] * sx;
                    let j10 = fy[0] + fy[2] * sy;
                    let j11 = fy[1] + fy[2] * sx;
                    let det = j00 * j11 - j01 * j10;
                    if det.abs() < 1.0e-12 {
                        break;
                    }
                    sx -= (j11 * rx - j01 * ry) / det;
                    sy -= (-j10 * rx + j00 * ry) / det;
                }
                (sx, sy)
            }
            Self::Scale { sx, sy } => (dx * sx, dy * sy),
        }
    }
}

pub(crate) struct DistortPlan {
    pub(crate) dst_w: usize,
    pub(crate) dst_h: usize,
    pub(crate) map: InverseMap,
}

fn render_inverse_map(image: &Image, plan: &DistortPlan, parallel: bool) -> Result<Image> {
    let (dst_w, dst_h, map) = (plan.dst_w, plan.dst_h, &plan.map);
    let ch = image.channels();
    let view = image.cache_view();
    let mut dst = vec![0.0; dst_w * dst_h * ch];
    let row_stride = dst_w * ch;
    let process_row = |(y, d_row): (usize, &mut [Quantum])| -> Result<()> {
        let mut scratch = BilinearScratch::new(ch);
        let dy = y as f64 + 0.5;
        for x in 0..dst_w {
            let dx = x as f64 + 0.5;
            let (sx, sy) = map.apply(dx, dy);
            let idx = x * ch;
            scratch.sample(&view, sx - 0.5, sy - 0.5, &mut d_row[idx..idx + ch])?;
        }
        Ok(())
    };
    if parallel {
        dst.par_chunks_exact_mut(row_stride)
            .enumerate()
            .try_for_each(process_row)?;
    } else {
        dst.chunks_exact_mut(row_stride)
            .enumerate()
            .try_for_each(process_row)?;
    }
    image.with_new_pixels(dst_w, dst_h, dst)
}

#[allow(clippy::too_many_arguments)]
fn x_shear_pass(
    src: &[Quantum],
    src_w: usize,
    src_h: usize,
    ch: usize,
    bg: &[Quantum],
    shear: f64,
    x_offset: isize,
    dst_w: usize,
    parallel: bool,
) -> Vec<Quantum> {
    let mut dst = vec![0.0; dst_w * src_h * ch];
    let row_stride = dst_w * ch;
    let process_row = |y: usize, dst_row: &mut [Quantum]| {
        let disp = shear * (y as f64 - (src_h as f64 - 1.0) * 0.5);
        for dx in 0..dst_w {
            let sx = dx as f64 - x_offset as f64 - disp;
            let s0 = sx.floor() as isize;
            let frac = sx - s0 as f64;
            let get = |ix: isize, c: usize| -> f64 {
                if ix >= 0 && (ix as usize) < src_w {
                    f64::from(src[(y * src_w + ix as usize) * ch + c])
                } else {
                    f64::from(bg[c])
                }
            };
            for c in 0..ch {
                let v = (1.0 - frac) * get(s0, c) + frac * get(s0 + 1, c);
                dst_row[dx * ch + c] = v.clamp(0.0, QUANTUM_RANGE_F64) as Quantum;
            }
        }
    };
    if parallel {
        dst.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, dst_row)| process_row(y, dst_row));
    } else {
        dst.chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, dst_row)| process_row(y, dst_row));
    }
    dst
}

#[allow(clippy::too_many_arguments)]
fn y_shear_pass(
    src: &[Quantum],
    src_w: usize,
    src_h: usize,
    ch: usize,
    bg: &[Quantum],
    shear: f64,
    y_offset: isize,
    dst_h: usize,
    parallel: bool,
) -> Vec<Quantum> {
    let mut dst = vec![0.0; src_w * dst_h * ch];
    let row_stride = src_w * ch;
    let process_row = |dy: usize, dst_row: &mut [Quantum]| {
        for x in 0..src_w {
            let disp = shear * (x as f64 - (src_w as f64 - 1.0) * 0.5);
            let sy = dy as f64 - y_offset as f64 - disp;
            let s0 = sy.floor() as isize;
            let frac = sy - s0 as f64;
            let get = |iy: isize, c: usize| -> f64 {
                if iy >= 0 && (iy as usize) < src_h {
                    f64::from(src[(iy as usize * src_w + x) * ch + c])
                } else {
                    f64::from(bg[c])
                }
            };
            for c in 0..ch {
                let v = (1.0 - frac) * get(s0, c) + frac * get(s0 + 1, c);
                dst_row[x * ch + c] = v.clamp(0.0, QUANTUM_RANGE_F64) as Quantum;
            }
        }
    };
    if parallel {
        dst.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(dy, dst_row)| process_row(dy, dst_row));
    } else {
        dst.chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(dy, dst_row)| process_row(dy, dst_row));
    }
    dst
}

pub fn shear_image(image: &Image, x_shear_deg: f64, y_shear_deg: f64) -> Result<Image> {
    if !x_shear_deg.is_finite() || !y_shear_deg.is_finite() {
        return Err(Error::InvalidArgument("shear angles must be finite".into()));
    }
    let sx = (-x_shear_deg.to_radians()).tan();
    let sy = y_shear_deg.to_radians().tan();
    let ch = image.channels();
    let bg = image.background_pixel();

    let (w0, h0) = (image.width(), image.height());
    let x_pad = (sx.abs() * (h0 as f64 - 1.0) * 0.5).ceil() as usize;
    let w1 = w0 + x_pad * 2;
    let pass1 = x_shear_pass(
        image.pixels(),
        w0,
        h0,
        ch,
        &bg,
        sx,
        x_pad as isize,
        w1,
        true,
    );

    let y_pad = (sy.abs() * (w1 as f64 - 1.0) * 0.5).ceil() as usize;
    let h2 = h0 + y_pad * 2;
    let pass2 = y_shear_pass(&pass1, w1, h0, ch, &bg, sy, y_pad as isize, h2, true);
    image.with_new_pixels(w1, h2, pass2)
}

pub fn shear_rotate_image(image: &Image, degrees: f64) -> Result<Image> {
    shear_rotate_image_impl(image, degrees, true)
}

pub fn shear_rotate_image_single(image: &Image, degrees: f64) -> Result<Image> {
    shear_rotate_image_impl(image, degrees, false)
}

pub(crate) struct ShearRotatePlan {
    pub(crate) base: Image,
    pub(crate) bg: Vec<Quantum>,
    pub(crate) x_shear: f64,
    pub(crate) y_shear: f64,
    pub(crate) x_pad1: usize,
    pub(crate) w1: usize,
    pub(crate) y_pad2: usize,
    pub(crate) h2: usize,
    pub(crate) x_off3: isize,
    pub(crate) dst_w: usize,
    pub(crate) dst_h: usize,
}

pub(crate) enum RotatePlan {
    Done(Image),
    Shear(ShearRotatePlan),
}

/// Splits an arbitrary rotation into an exact quadrant rotation plus a three-pass shear.
pub(crate) fn plan_shear_rotate(image: &Image, degrees: f64, parallel: bool) -> Result<RotatePlan> {
    if !degrees.is_finite() {
        return Err(Error::InvalidArgument(
            "rotation angle must be finite".into(),
        ));
    }
    let mut angle = degrees.rem_euclid(360.0);
    if (angle - 360.0).abs() < 1.0e-9 || angle.abs() < 1.0e-9 {
        return Ok(RotatePlan::Done(image.clone()));
    }
    for right in [90.0, 180.0, 270.0] {
        if (angle - right).abs() < 1.0e-9 {
            let rotated = if parallel {
                integral_rotate_image(image, right as isize)
            } else {
                integral_rotate_image_single(image, right as isize)
            };
            return rotated.map(RotatePlan::Done);
        }
    }

    let mut base = image.clone();
    if angle > 315.0 {
        angle -= 360.0;
    } else if angle > 225.0 {
        base = if parallel {
            integral_rotate_image(&base, 270)?
        } else {
            integral_rotate_image_single(&base, 270)?
        };
        angle -= 270.0;
    } else if angle > 135.0 {
        base = if parallel {
            integral_rotate_image(&base, 180)?
        } else {
            integral_rotate_image_single(&base, 180)?
        };
        angle -= 180.0;
    } else if angle > 45.0 {
        base = if parallel {
            integral_rotate_image(&base, 90)?
        } else {
            integral_rotate_image_single(&base, 90)?
        };
        angle -= 90.0;
    }

    let theta = angle.to_radians();
    let x_shear = -(theta * 0.5).tan();
    let y_shear = theta.sin();
    let bg = base.background_pixel();

    let (w0, h0) = (base.width(), base.height());
    let dst_w = ((w0 as f64 * theta.cos().abs() + h0 as f64 * theta.sin().abs()) + 0.5)
        .floor()
        .max(1.0) as usize;
    let dst_h = ((w0 as f64 * theta.sin().abs() + h0 as f64 * theta.cos().abs()) + 0.5)
        .floor()
        .max(1.0) as usize;
    let x_pad1 = ((x_shear.abs() * (h0 as f64 - 1.0) * 0.5).ceil() as usize).max(1);
    let w1 = w0 + x_pad1 * 2;
    let y_pad2 = ((y_shear.abs() * (w1 as f64 - 1.0) * 0.5).ceil() as usize).max(1);
    let h2 = h0 + y_pad2 * 2;
    let x_off3 = (dst_w as isize - w1 as isize) / 2;
    Ok(RotatePlan::Shear(ShearRotatePlan {
        base,
        bg,
        x_shear,
        y_shear,
        x_pad1,
        w1,
        y_pad2,
        h2,
        x_off3,
        dst_w,
        dst_h,
    }))
}

/// Crops the centered `dst_w x dst_h` window out of the third shear pass output.
pub(crate) fn finish_shear_rotate(plan: &ShearRotatePlan, p3: &[Quantum]) -> Result<Image> {
    let (dst_w, dst_h, h2) = (plan.dst_w, plan.dst_h, plan.h2);
    let ch = plan.base.channels();
    let y_crop = h2.saturating_sub(dst_h) / 2;
    let mut final_buf = Vec::with_capacity(dst_w * dst_h * ch);
    for y in 0..dst_h {
        let sy = (y + y_crop).min(h2 - 1);
        final_buf.extend_from_slice(&p3[sy * dst_w * ch..(sy + 1) * dst_w * ch]);
    }
    plan.base.with_new_pixels(dst_w, dst_h, final_buf)
}

fn shear_rotate_image_impl(image: &Image, degrees: f64, parallel: bool) -> Result<Image> {
    let plan = match plan_shear_rotate(image, degrees, parallel)? {
        RotatePlan::Done(out) => return Ok(out),
        RotatePlan::Shear(plan) => plan,
    };
    let base = &plan.base;
    let (ch, bg) = (base.channels(), &plan.bg);
    let (w0, h0) = (base.width(), base.height());
    let p1 = x_shear_pass(
        base.pixels(),
        w0,
        h0,
        ch,
        bg,
        plan.x_shear,
        plan.x_pad1 as isize,
        plan.w1,
        parallel,
    );
    let p2 = y_shear_pass(
        &p1,
        plan.w1,
        h0,
        ch,
        bg,
        plan.y_shear,
        plan.y_pad2 as isize,
        plan.h2,
        parallel,
    );
    let p3 = x_shear_pass(
        &p2,
        plan.w1,
        plan.h2,
        ch,
        bg,
        plan.x_shear,
        plan.x_off3,
        plan.dst_w,
        parallel,
    );
    finish_shear_rotate(&plan, &p3)
}

/// 임의 각도(`degrees`)만큼 이미지를 회전합니다(내부적으로 Paeth 3-pass 전단 회전을 사용합니다).
pub fn rotate_image(image: &Image, degrees: f64) -> Result<Image> {
    shear_rotate_image(image, degrees)
}

/// -15도~+15도 범위를 0.5도 간격으로 투영 프로파일 분산 탐색하여 기울어진 이미지를 자동 수평 보정합니다.
pub fn deskew_image(image: &Image) -> Result<Image> {
    let (w, h) = (image.width(), image.height());
    let ch = image.channels();
    let src = image.pixels();
    let mut best_angle = 0.0_f64;
    let mut best_score = -1.0_f64;
    let mut bins = vec![0.0_f64; h * 2];

    for step in -30..=30 {
        let angle = step as f64 * 0.5;
        let rad = angle.to_radians();
        let sin_a = rad.sin();
        let cos_a = rad.cos();
        bins.fill(0.0);
        let offset = h as f64 * 0.5;
        for y in 0..h {
            for x in 0..w {
                let luma = f64::from(src[(y * w + x) * ch]);
                let proj = ((x as f64 - w as f64 * 0.5) * sin_a + (y as f64) * cos_a + offset)
                    .round() as isize;
                if proj >= 0 && (proj as usize) < bins.len() {
                    bins[proj as usize] += luma;
                }
            }
        }
        let score: f64 = bins.iter().map(|&v| v * v).sum();
        if score > best_score {
            best_score = score;
            best_angle = angle;
        }
    }
    shear_rotate_image(image, -best_angle)
}

fn invert_affine(m: &AffineMatrix) -> Result<AffineMatrix> {
    let det = m.sx * m.sy - m.rx * m.ry;
    if det.abs() < 1.0e-12 {
        return Err(Error::InvalidArgument("singular affine matrix".into()));
    }
    let inv = 1.0 / det;
    let sx = m.sy * inv;
    let rx = -m.rx * inv;
    let ry = -m.ry * inv;
    let sy = m.sx * inv;
    Ok(AffineMatrix {
        sx,
        rx,
        ry,
        sy,
        tx: -(sx * m.tx + ry * m.ty),
        ty: -(rx * m.tx + sy * m.ty),
    })
}

fn plan_affine(image: &Image, m: &AffineMatrix, best_fit: bool) -> Result<DistortPlan> {
    let inv = invert_affine(m)?;
    let (w, h) = (image.width() as f64, image.height() as f64);
    let (dst_w, dst_h, off_x, off_y) = if best_fit {
        let corners = [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)];
        let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
        let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        for (cx, cy) in corners {
            let dx = m.sx * cx + m.ry * cy + m.tx;
            let dy = m.rx * cx + m.sy * cy + m.ty;
            min_x = min_x.min(dx);
            min_y = min_y.min(dy);
            max_x = max_x.max(dx);
            max_y = max_y.max(dy);
        }
        let ox = min_x.floor();
        let oy = min_y.floor();
        (
            (max_x.ceil() - ox).max(1.0) as usize,
            (max_y.ceil() - oy).max(1.0) as usize,
            ox,
            oy,
        )
    } else {
        (image.width(), image.height(), 0.0, 0.0)
    };

    Ok(DistortPlan {
        dst_w,
        dst_h,
        map: InverseMap::Affine { inv, off_x, off_y },
    })
}

pub(crate) fn plan_affine_transform(image: &Image, affine: &AffineMatrix) -> Result<DistortPlan> {
    plan_affine(image, affine, true)
}

/// 아핀 행렬을 이미지에 적용합니다(멀티스레드, 출력 캔버스 크기를 자동 맞춤).
pub fn affine_transform_image(image: &Image, affine: &AffineMatrix) -> Result<Image> {
    render_inverse_map(image, &plan_affine_transform(image, affine)?, true)
}

/// 아핀 행렬을 이미지에 적용합니다(단일 스레드).
pub fn affine_transform_image_single(image: &Image, affine: &AffineMatrix) -> Result<Image> {
    render_inverse_map(image, &plan_affine_transform(image, affine)?, false)
}

/// 부분 피벗팅 가우스-조르단 소거법으로 선형 연립방정식 `Ax = b`를 풉니다.
fn solve_linear_system(mut a: Vec<Vec<f64>>, mut b: Vec<f64>) -> Result<Vec<f64>> {
    let n = b.len();
    for col in 0..n {
        let mut pivot = col;
        for row in col + 1..n {
            if a[row][col].abs() > a[pivot][col].abs() {
                pivot = row;
            }
        }
        if a[pivot][col].abs() < 1.0e-12 {
            return Err(Error::InvalidArgument(
                "degenerate distort control points".into(),
            ));
        }
        a.swap(col, pivot);
        b.swap(col, pivot);
        let div = a[col][col];
        for item in a[col].iter_mut().take(n).skip(col) {
            *item /= div;
        }
        b[col] /= div;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[row][col];
            let (pivot_row, target_row) = if row < col {
                let (left, right) = a.split_at_mut(col);
                (&right[0], &mut left[row])
            } else {
                let (left, right) = a.split_at_mut(row);
                (&left[col], &mut right[0])
            };
            for (dst_val, &piv_val) in target_row
                .iter_mut()
                .zip(pivot_row.iter())
                .take(n)
                .skip(col)
            {
                *dst_val -= factor * piv_val;
            }
            b[row] -= factor * b[col];
        }
    }
    Ok(b)
}

fn fit_affine_least_squares(pts: &[(f64, f64, f64, f64)]) -> Result<AffineMatrix> {
    let mut ata = vec![vec![0.0; 3]; 3];
    let mut bx = vec![0.0; 3];
    let mut by = vec![0.0; 3];
    for &(sx, sy, dx, dy) in pts {
        let row = [sx, sy, 1.0];
        for i in 0..3 {
            bx[i] += row[i] * dx;
            by[i] += row[i] * dy;
            for j in 0..3 {
                ata[i][j] += row[i] * row[j];
            }
        }
    }
    let cx = solve_linear_system(ata.clone(), bx)?;
    let cy = solve_linear_system(ata, by)?;
    Ok(AffineMatrix {
        sx: cx[0],
        ry: cx[1],
        tx: cx[2],
        rx: cy[0],
        sy: cy[1],
        ty: cy[2],
    })
}

fn fit_perspective_inverse(pts: &[(f64, f64, f64, f64)]) -> Result<[f64; 8]> {
    let mut a = Vec::with_capacity(8);
    let mut b = Vec::with_capacity(8);
    for &(sx, sy, dx, dy) in &pts[..4] {
        a.push(vec![dx, dy, 1.0, 0.0, 0.0, 0.0, -dx * sx, -dy * sx]);
        b.push(sx);
        a.push(vec![0.0, 0.0, 0.0, dx, dy, 1.0, -dx * sy, -dy * sy]);
        b.push(sy);
    }
    let sol = solve_linear_system(a, b)?;
    Ok(sol.try_into().unwrap())
}

fn parse_control_pairs(
    args: &[f64],
    min_pairs: usize,
    name: &str,
) -> Result<Vec<(f64, f64, f64, f64)>> {
    if args.len() < min_pairs * 4 || !args.len().is_multiple_of(4) {
        return Err(Error::InvalidArgument(format!(
            "{name} requires at least {min_pairs} control point pairs ({} values)",
            min_pairs * 4
        )));
    }
    Ok(args
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| (c[0], c[1], c[2], c[3]))
        .collect())
}

/// 지정한 `DistortMethod`와 제어점/계수 인자로 이미지를 왜곡합니다(멀티스레드).
pub fn distort_image(
    image: &Image,
    method: DistortMethod,
    args: &[f64],
    best_fit: bool,
) -> Result<Image> {
    render_inverse_map(image, &plan_distort(image, method, args, best_fit)?, true)
}

/// 지정한 `DistortMethod`와 제어점/계수 인자로 이미지를 왜곡합니다(단일 스레드).
pub fn distort_image_single(
    image: &Image,
    method: DistortMethod,
    args: &[f64],
    best_fit: bool,
) -> Result<Image> {
    render_inverse_map(image, &plan_distort(image, method, args, best_fit)?, false)
}

pub(crate) fn plan_distort(
    image: &Image,
    method: DistortMethod,
    args: &[f64],
    best_fit: bool,
) -> Result<DistortPlan> {
    let (dst_w, dst_h) = (image.width(), image.height());
    let same_size = |map| DistortPlan { dst_w, dst_h, map };
    match method {
        DistortMethod::AffineProjection => {
            if args.len() != 6 {
                return Err(Error::InvalidArgument(
                    "AffineProjection requires 6 arguments (sx,rx,ry,sy,tx,ty)".into(),
                ));
            }
            let m = AffineMatrix {
                sx: args[0],
                rx: args[1],
                ry: args[2],
                sy: args[3],
                tx: args[4],
                ty: args[5],
            };
            plan_affine(image, &m, best_fit)
        }
        DistortMethod::Affine => {
            let pts = parse_control_pairs(args, 3, "Affine")?;
            let m = fit_affine_least_squares(&pts)?;
            plan_affine(image, &m, best_fit)
        }
        DistortMethod::ScaleRotateTranslate => {
            let cx = dst_w as f64 * 0.5;
            let cy = dst_h as f64 * 0.5;
            let (ox, oy, sx, sy, angle_deg, nx, ny) = match args.len() {
                1 => (cx, cy, 1.0, 1.0, args[0], cx, cy),
                2 => (cx, cy, args[0], args[0], args[1], cx, cy),
                4 => (
                    args[0], args[1], args[2], args[2], args[3], args[0], args[1],
                ),
                6 => (
                    args[0], args[1], args[2], args[2], args[3], args[4], args[5],
                ),
                7 => (
                    args[0], args[1], args[2], args[3], args[4], args[5], args[6],
                ),
                _ => {
                    return Err(Error::InvalidArgument(
                        "ScaleRotateTranslate expects 1, 2, 4, 6, or 7 arguments".into(),
                    ));
                }
            };
            let rad = angle_deg.to_radians();
            let (cos_a, sin_a) = (rad.cos(), rad.sin());
            let (a, b, c, d) = (sx * cos_a, -sy * sin_a, sx * sin_a, sy * cos_a);
            let m = AffineMatrix {
                sx: a,
                rx: c,
                ry: b,
                sy: d,
                tx: nx - (a * ox + b * oy),
                ty: ny - (c * ox + d * oy),
            };
            plan_affine(image, &m, best_fit)
        }
        DistortMethod::PerspectiveProjection => {
            if args.len() != 8 {
                return Err(Error::InvalidArgument(
                    "PerspectiveProjection requires 8 coefficients".into(),
                ));
            }
            let (a, b, c, d, e, f, g, h) = (
                args[0], args[1], args[2], args[3], args[4], args[5], args[6], args[7],
            );
            let inv = [
                e - f * h,
                c * h - b,
                b * f - c * e,
                f * g - d,
                a - c * g,
                c * d - a * f,
                d * h - e * g,
                b * g - a * h,
                a * e - b * d,
            ];
            Ok(same_size(InverseMap::ProjectiveGuarded(inv)))
        }
        DistortMethod::Perspective => {
            let pts = parse_control_pairs(args, 4, "Perspective")?;
            let c = fit_perspective_inverse(&pts)?;
            Ok(same_size(InverseMap::Perspective(c)))
        }
        DistortMethod::BilinearReverse => {
            let pts = parse_control_pairs(args, 4, "BilinearReverse")?;
            let mut a = Vec::with_capacity(4);
            let mut bx = Vec::with_capacity(4);
            let mut by = Vec::with_capacity(4);
            for &(sx, sy, dx, dy) in &pts[..4] {
                a.push(vec![dx, dy, dx * dy, 1.0]);
                bx.push(sx);
                by.push(sy);
            }
            let cx = solve_linear_system(a.clone(), bx)?;
            let cy = solve_linear_system(a, by)?;
            Ok(same_size(InverseMap::BilinearReverse {
                cx: cx.try_into().unwrap(),
                cy: cy.try_into().unwrap(),
            }))
        }
        DistortMethod::BilinearForward => {
            let pts = parse_control_pairs(args, 4, "BilinearForward")?;
            let mut a = Vec::with_capacity(4);
            let mut bx = Vec::with_capacity(4);
            let mut by = Vec::with_capacity(4);
            for &(sx, sy, dx, dy) in &pts[..4] {
                a.push(vec![sx, sy, sx * sy, 1.0]);
                bx.push(dx);
                by.push(dy);
            }
            let fx = solve_linear_system(a.clone(), bx)?;
            let fy = solve_linear_system(a, by)?;
            Ok(same_size(InverseMap::BilinearForward {
                fx: fx.try_into().unwrap(),
                fy: fy.try_into().unwrap(),
            }))
        }
    }
}

pub(crate) fn plan_distort_resize(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
) -> Result<DistortPlan> {
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    Ok(DistortPlan {
        dst_w,
        dst_h,
        map: InverseMap::Scale {
            sx: image.width() as f64 / dst_w as f64,
            sy: image.height() as f64 / dst_h as f64,
        },
    })
}

pub fn distort_resize_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    render_inverse_map(image, &plan_distort_resize(image, dst_w, dst_h)?, true)
}
