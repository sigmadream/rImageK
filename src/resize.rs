//! 23종 보간 필터를 지원하는 분리형 2패스(수평·수직) 리사이즈, 썸네일, 리샘플링 파이프라인을 제공합니다.
//!
//! 필터 가중치 테이블 계산(`plan_resize`)은 CPU와 CUDA 백엔드가 공통으로 재사용합니다.

use std::f64::consts::PI;

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::geometry::parse_meta_geometry;
use crate::image::{Image, PixelTrait};
use crate::quantum::{QUANTUM_RANGE_F64, Quantum};
use crate::simd::convolve_accumulate;

/// 리사이즈 시 픽셀 가중치 계산에 사용할 보간·리샘플링 필터 종류입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FilterType {
    #[default]
    Undefined,
    Point,
    Box,
    Triangle,
    Hermite,
    Cubic,
    Catrom,
    Mitchell,
    Lanczos,
    Lanczos2,
    Gaussian,
    LanczosSharp,
    Lanczos2Sharp,
    LanczosRadius,
    Robidoux,
    RobidouxSharp,
    Spline,
    Lagrange,
    Kaiser,
    Sinc,
    SincFast,
    Jinc,
    MagicKernelSharp2013,
    MagicKernelSharp2021,
}

/// 필터 종류, 지지 반경(`support`), 블러 계수(`blur`) 등 1D 커널 평가에 필요한 파라미터입니다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ResizeFilter {
    pub filter_type: FilterType,
    pub support: f64,
    pub blur: f64,
    pub window_support: f64,
    pub scale: f64,
}

/// 축소 시 `Lanczos`, 확대·동일 크기 시 `Mitchell`을 기본 필터로 선택합니다.
pub fn default_filter_for(src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> FilterType {
    if dst_w * dst_h < src_w * src_h {
        FilterType::Lanczos
    } else {
        FilterType::Mitchell
    }
}

fn sinc_fast(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0e-8 {
        return 1.0;
    }
    let px = PI * x;
    px.sin() / px
}

fn jinc(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0e-8 {
        return 1.0;
    }
    let px = PI * x;
    // Series / asymptotic approximation for 2 * J1(px) / px
    let j1 = if px < 8.0 {
        let mut term = 0.5 * px;
        let mut sum = term;
        let x2 = -0.25 * px * px;
        for k in 1..=20 {
            term *= x2 / ((k as f64) * ((k + 1) as f64));
            sum += term;
            if term.abs() < 1.0e-15 {
                break;
            }
        }
        sum
    } else {
        let z = 8.0 / px;
        let y = z * z;
        let xx = px - 2.356194490192345;
        let p1 = 1.0
            + y * (0.183105e-2
                + y * (-0.3516396496e-4 + y * (0.2457520174e-5 - y * 0.240337019e-6)));
        let q1 = 0.04687499995
            + y * (-0.2002690873e-3
                + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)));
        (2.0 / (PI * px)).sqrt() * (xx.cos() * p1 - z * xx.sin() * q1)
    };
    2.0 * j1 / px
}

fn cubic_bc(x: f64, b: f64, c: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((12.0 - 9.0 * b - 6.0 * c) * x * x * x
            + (-18.0 + 12.0 * b + 6.0 * c) * x * x
            + (6.0 - 2.0 * b))
            / 6.0
    } else if x < 2.0 {
        ((-b - 6.0 * c) * x * x * x
            + (6.0 * b + 30.0 * c) * x * x
            + (-12.0 * b - 48.0 * c) * x
            + (8.0 * b + 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

fn bessel_i0(x: f64) -> f64 {
    let y = (x * 0.5) * (x * 0.5);
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=25 {
        term *= y / ((k as f64) * (k as f64));
        sum += term;
        if term < 1.0e-15 * sum {
            break;
        }
    }
    sum
}

fn lagrange_kernel(x: f64) -> f64 {
    let x = x.abs();
    // 4-tap piecewise cubic Lagrange (order 3, support 2.0)
    if x < 1.0 {
        0.5 * (x - 2.0) * (x + 1.0) * (x - 1.0)
    } else if x < 2.0 {
        -(x - 1.0) * (x - 2.0) * (x - 3.0) / 6.0
    } else {
        0.0
    }
}

fn mks_2013(x: f64) -> f64 {
    let x = x.abs();
    if x <= 0.5 {
        17.0 / 16.0 - 7.0 / 4.0 * x * x
    } else if x <= 1.5 {
        -3.0 / 2.0 * x * x + 11.0 / 4.0 * x - 1.0 / 2.0 + 7.0 / 4.0 * (x - 1.0).abs()
    } else if x <= 2.5 {
        (5.0 / 2.0 - x).powi(2) * (-1.0 / 16.0)
    } else {
        0.0
    }
}

pub fn acquire_resize_filter(filter: FilterType, blur: f64) -> ResizeFilter {
    let (support, window_support, scale) = match filter {
        FilterType::Point => (0.0, 0.0, 1.0),
        FilterType::Box => (0.5, 0.5, 1.0),
        FilterType::Triangle | FilterType::Hermite => (1.0, 1.0, 1.0),
        FilterType::Cubic
        | FilterType::Catrom
        | FilterType::Mitchell
        | FilterType::Robidoux
        | FilterType::RobidouxSharp
        | FilterType::Spline
        | FilterType::Lagrange => (2.0, 2.0, 1.0),
        FilterType::Gaussian => (2.0, 2.0, 1.0),
        FilterType::Lanczos2 => (2.0, 2.0, 1.0),
        FilterType::Lanczos2Sharp => (2.0, 2.0, 0.9549963639785485),
        FilterType::Lanczos | FilterType::Undefined => (3.0, 3.0, 1.0),
        FilterType::LanczosSharp => (3.0, 3.0, 0.9812505644269356),
        FilterType::LanczosRadius => (3.0, 3.0, 1.0),
        FilterType::Kaiser => (3.0, 3.0, 1.0),
        FilterType::Sinc | FilterType::SincFast | FilterType::Jinc => (4.0, 4.0, 1.0),
        FilterType::MagicKernelSharp2013 => (2.5, 2.5, 1.0),
        FilterType::MagicKernelSharp2021 => (4.5, 4.5, 1.0),
    };
    ResizeFilter {
        filter_type: filter,
        support: support * blur,
        blur,
        window_support,
        scale,
    }
}

pub fn evaluate_filter(filter: &ResizeFilter, x: f64) -> f64 {
    let x = (x / filter.blur).abs();
    match filter.filter_type {
        FilterType::Point => {
            if x <= 0.5 {
                1.0
            } else {
                0.0
            }
        }
        FilterType::Box => {
            if x <= 0.5 {
                1.0
            } else {
                0.0
            }
        }
        FilterType::Triangle => (1.0 - x).max(0.0),
        FilterType::Hermite => {
            if x < 1.0 {
                (2.0 * x - 3.0) * x * x + 1.0
            } else {
                0.0
            }
        }
        FilterType::Cubic | FilterType::Spline => cubic_bc(x, 1.0, 0.0),
        FilterType::Catrom => cubic_bc(x, 0.0, 0.5),
        FilterType::Mitchell => cubic_bc(x, 1.0 / 3.0, 1.0 / 3.0),
        FilterType::Robidoux => cubic_bc(x, 0.3782157550939986, 0.3108921224530007),
        FilterType::RobidouxSharp => cubic_bc(x, 0.2620145123990142, 0.3689927438004929),
        FilterType::Lagrange => lagrange_kernel(x),
        FilterType::Gaussian => {
            if x < 2.0 {
                (-2.0 * x * x).exp() * (2.0 / PI).sqrt()
            } else {
                0.0
            }
        }
        FilterType::Lanczos
        | FilterType::LanczosSharp
        | FilterType::LanczosRadius
        | FilterType::Undefined => {
            if x < 3.0 {
                sinc_fast(x * filter.scale) * sinc_fast(x / 3.0)
            } else {
                0.0
            }
        }
        FilterType::Lanczos2 | FilterType::Lanczos2Sharp => {
            if x < 2.0 {
                sinc_fast(x * filter.scale) * sinc_fast(x / 2.0)
            } else {
                0.0
            }
        }
        FilterType::Kaiser => {
            if x < 3.0 {
                let alpha = 6.5;
                let ratio = x / 3.0;
                sinc_fast(x) * bessel_i0(alpha * (1.0 - ratio * ratio).max(0.0).sqrt())
                    / bessel_i0(alpha)
            } else {
                0.0
            }
        }
        FilterType::Sinc | FilterType::SincFast => {
            if x < 4.0 {
                sinc_fast(x) * sinc_fast(x / 4.0)
            } else {
                0.0
            }
        }
        FilterType::Jinc => {
            if x < 4.0 {
                jinc(x) * jinc(x / 4.0)
            } else {
                0.0
            }
        }
        FilterType::MagicKernelSharp2013 => mks_2013(x),
        FilterType::MagicKernelSharp2021 => {
            if x < 2.5 {
                mks_2013(x)
            } else if x < 4.5 {
                let t = 4.5 - x;
                0.002 * t * t
            } else {
                0.0
            }
        }
    }
}

pub fn sample_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    let ch = image.channels();
    let src_w = image.width();
    let src_h = image.height();
    let src = image.pixels();
    let mut dst = vec![0.0; dst_w * dst_h * ch];

    let x_offset: Vec<usize> = (0..dst_w)
        .map(|x| {
            ((x as f64 + 0.5) * src_w as f64 / dst_w as f64 - 0.5)
                .floor()
                .clamp(0.0, (src_w - 1) as f64) as usize
        })
        .collect();
    for y in 0..dst_h {
        let sy = ((y as f64 + 0.5) * src_h as f64 / dst_h as f64 - 0.5)
            .floor()
            .clamp(0.0, (src_h - 1) as f64) as usize;
        for (x, &sx) in x_offset.iter().enumerate() {
            let s_idx = (sy * src_w + sx) * ch;
            let d_idx = (y * dst_w + x) * ch;
            dst[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
        }
    }
    image.with_new_pixels(dst_w, dst_h, dst)
}

pub fn sample_image_geometry(image: &Image, spec: &str) -> Result<Image> {
    let (_, rect) = parse_meta_geometry(spec, image.width(), image.height())?;
    sample_image(image, rect.width, rect.height)
}

fn scale_1d_axis(
    src: &[Quantum],
    src_w: usize,
    src_h: usize,
    ch: usize,
    dst_w: usize,
    horizontal: bool,
    parallel: bool,
) -> Vec<Quantum> {
    if horizontal {
        let mut dst = vec![0.0; dst_w * src_h * ch];
        let x_scale = dst_w as f64 / src_w as f64;
        let row_len = dst_w * ch;
        let process_row = |y: usize, d_row: &mut [Quantum]| {
            let mut acc = vec![0.0_f64; ch];
            for x in 0..dst_w {
                let s0 = x as f64 / x_scale;
                let s1 = (x + 1) as f64 / x_scale;
                let start = (s0.floor() as usize).min(src_w - 1);
                let stop = ((s1 - 1.0e-12).floor() as usize).min(src_w - 1);
                acc.fill(0.0);
                let mut total_w = 0.0_f64;
                for sx in start..=stop {
                    let left = s0.max(sx as f64);
                    let right = s1.min((sx + 1) as f64);
                    let w = (right - left).max(0.0);
                    let idx = (y * src_w + sx) * ch;
                    convolve_accumulate(&mut acc, &src[idx..idx + ch], w);
                    total_w += w;
                }
                let d_idx = x * ch;
                let inv = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
                for c in 0..ch {
                    d_row[d_idx + c] = (acc[c] * inv) as Quantum;
                }
            }
        };
        if parallel {
            dst.par_chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(y, d_row)| process_row(y, d_row));
        } else {
            dst.chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(y, d_row)| process_row(y, d_row));
        }
        dst
    } else {
        let mut dst = vec![0.0; src_w * dst_w * ch];
        let y_scale = dst_w as f64 / src_h as f64;
        let row_len = src_w * ch;
        let process_row = |y: usize, d_row: &mut [Quantum]| {
            let s0 = y as f64 / y_scale;
            let s1 = (y + 1) as f64 / y_scale;
            let start = (s0.floor() as usize).min(src_h - 1);
            let stop = ((s1 - 1.0e-12).floor() as usize).min(src_h - 1);
            let mut acc = vec![0.0_f64; row_len];
            let mut total_w = 0.0_f64;
            for sy in start..=stop {
                let top = s0.max(sy as f64);
                let bottom = s1.min((sy + 1) as f64);
                let w = (bottom - top).max(0.0);
                let row = &src[sy * row_len..(sy + 1) * row_len];
                convolve_accumulate(&mut acc, row, w);
                total_w += w;
            }
            let inv = if total_w > 0.0 { 1.0 / total_w } else { 1.0 };
            for (d, &a) in d_row.iter_mut().zip(acc.iter()) {
                *d = (a * inv) as Quantum;
            }
        };
        if parallel {
            dst.par_chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(y, d_row)| process_row(y, d_row));
        } else {
            dst.chunks_exact_mut(row_len)
                .enumerate()
                .for_each(|(y, d_row)| process_row(y, d_row));
        }
        dst
    }
}

pub fn scale_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    scale_image_impl(image, dst_w, dst_h, true)
}

pub fn scale_image_single(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    scale_image_impl(image, dst_w, dst_h, false)
}

fn scale_image_impl(image: &Image, dst_w: usize, dst_h: usize, parallel: bool) -> Result<Image> {
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    let ch = image.channels();
    let inter = scale_1d_axis(
        image.pixels(),
        image.width(),
        image.height(),
        ch,
        dst_w,
        true,
        parallel,
    );
    let final_buf = scale_1d_axis(&inter, dst_w, image.height(), ch, dst_h, false, parallel);
    image.with_new_pixels(dst_w, dst_h, final_buf)
}

pub fn scale_image_geometry(image: &Image, spec: &str) -> Result<Image> {
    let (_, rect) = parse_meta_geometry(spec, image.width(), image.height())?;
    scale_image(image, rect.width, rect.height)
}

pub fn magnify_image(image: &Image) -> Result<Image> {
    resize_image(
        image,
        image.width() * 2,
        image.height() * 2,
        FilterType::Triangle,
        1.0,
    )
}

pub fn minify_image(image: &Image) -> Result<Image> {
    resize_image(
        image,
        (image.width() / 2).max(1),
        (image.height() / 2).max(1),
        FilterType::Lanczos,
        1.0,
    )
}

pub fn interpolative_resize_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    resize_image(image, dst_w, dst_h, FilterType::Triangle, 1.0)
}

pub(crate) struct AxisContributions {
    pub(crate) start: usize,
    pub(crate) weights: Vec<f64>,
}

fn build_contributions(
    src_n: usize,
    dst_n: usize,
    filter: &ResizeFilter,
) -> Vec<AxisContributions> {
    let scale = dst_n as f64 / src_n as f64;
    let clamped_scale = scale.min(1.0);
    let support = (filter.support / clamped_scale).max(0.5);
    let mut table = Vec::with_capacity(dst_n);

    for i in 0..dst_n {
        let bisect = (i as f64 + 0.5) / scale - 0.5;
        let start = ((bisect - support + 0.5).floor() as isize).max(0) as usize;
        let stop = ((bisect + support + 0.5).floor() as isize).min(src_n as isize - 1) as usize;
        let mut weights = Vec::with_capacity(stop.saturating_sub(start) + 1);
        let mut density = 0.0_f64;
        for j in start..=stop {
            let w = evaluate_filter(filter, (j as f64 - bisect) * clamped_scale);
            weights.push(w);
            density += w;
        }
        if density != 0.0 && density != 1.0 {
            let inv = 1.0 / density;
            for w in &mut weights {
                *w *= inv;
            }
        }
        table.push(AxisContributions { start, weights });
    }
    table
}

fn should_update_channel(image: &Image, c: usize) -> bool {
    let trait_ok = image
        .channel_traits()
        .get(c)
        .is_none_or(|t| t.contains(PixelTrait::UPDATE));
    let mask_ok =
        image
            .channel_mask()
            .contains_channel_index(c, image.colorspace(), image.has_alpha());
    trait_ok && mask_ok
}

pub(crate) fn copy_source_coord(i: usize, dst_n: usize, src_n: usize) -> usize {
    let scale = dst_n as f64 / src_n as f64;
    let bisect = (i as f64 + 0.5) / scale;
    (bisect.floor() as usize).min(src_n - 1)
}

struct ConvolveConfig<'a> {
    ch: usize,
    alpha_idx: Option<usize>,
    blend_alpha: bool,
    clamp_output: bool,
    active: &'a [bool],
}

fn convolve_1d_pixel<'s, F>(
    cfg: &ConvolveConfig<'_>,
    all_active: bool,
    contrib: &AxisContributions,
    mut src_pixel: F,
    copy_pixel: &[Quantum],
    acc: &mut [f64],
    dst_pixel: &mut [Quantum],
) where
    F: FnMut(usize) -> &'s [Quantum],
{
    acc.fill(0.0);
    let mut alpha_weight_sum = 0.0_f64;
    let use_blend = cfg.blend_alpha && cfg.alpha_idx.is_some();
    if !use_blend && all_active {
        for (k, &w) in contrib.weights.iter().enumerate() {
            let sp = src_pixel(contrib.start + k);
            convolve_accumulate(acc, sp, w);
        }
    } else {
        for (k, &w) in contrib.weights.iter().enumerate() {
            let sp = src_pixel(contrib.start + k);
            if let Some(ai) = cfg.alpha_idx
                && cfg.blend_alpha
            {
                let a_val = f64::from(sp[ai]) / QUANTUM_RANGE_F64;
                alpha_weight_sum += w * a_val;
                for c in 0..cfg.ch {
                    if !cfg.active[c] {
                        continue;
                    }
                    if c == ai {
                        acc[c] += w * f64::from(sp[c]);
                    } else {
                        acc[c] += w * a_val * f64::from(sp[c]);
                    }
                }
            } else {
                for c in 0..cfg.ch {
                    if cfg.active[c] {
                        acc[c] += w * f64::from(sp[c]);
                    }
                }
            }
        }
    }
    for c in 0..cfg.ch {
        if !cfg.active[c] {
            dst_pixel[c] = copy_pixel[c];
        } else {
            let val = if Some(c) != cfg.alpha_idx && cfg.blend_alpha && cfg.alpha_idx.is_some() {
                if alpha_weight_sum > 1.0e-12 {
                    acc[c] / alpha_weight_sum
                } else {
                    0.0
                }
            } else {
                acc[c]
            };
            dst_pixel[c] = if cfg.clamp_output {
                val.clamp(0.0, QUANTUM_RANGE_F64) as Quantum
            } else {
                val as Quantum
            };
        }
    }
}

fn convolve_horizontal(
    src: &[Quantum],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    cfg: &ConvolveConfig<'_>,
    contribs: &[AxisContributions],
    parallel: bool,
) -> Vec<Quantum> {
    let ch = cfg.ch;
    let all_active = cfg.active.iter().all(|&a| a);
    let mut dst = vec![0.0; dst_w * src_h * ch];
    let s_stride = src_w * ch;
    let d_stride = dst_w * ch;
    let process_row = |y: usize, d_row: &mut [Quantum]| {
        let s_row = &src[y * s_stride..(y + 1) * s_stride];
        let mut acc = vec![0.0_f64; ch];
        for (x, contrib) in contribs.iter().enumerate() {
            let copy_sx = copy_source_coord(x, dst_w, src_w);
            convolve_1d_pixel(
                cfg,
                all_active,
                contrib,
                |sx| &s_row[sx * ch..(sx + 1) * ch],
                &s_row[copy_sx * ch..(copy_sx + 1) * ch],
                &mut acc,
                &mut d_row[x * ch..(x + 1) * ch],
            );
        }
    };
    if parallel {
        dst.par_chunks_exact_mut(d_stride)
            .enumerate()
            .for_each(|(y, d_row)| process_row(y, d_row));
    } else {
        dst.chunks_exact_mut(d_stride)
            .enumerate()
            .for_each(|(y, d_row)| process_row(y, d_row));
    }
    dst
}

fn convolve_vertical(
    src: &[Quantum],
    src_w: usize,
    src_h: usize,
    dst_h: usize,
    cfg: &ConvolveConfig<'_>,
    contribs: &[AxisContributions],
    parallel: bool,
) -> Vec<Quantum> {
    let ch = cfg.ch;
    let all_active = cfg.active.iter().all(|&a| a);
    let mut dst = vec![0.0; src_w * dst_h * ch];
    let row_stride = src_w * ch;
    let process_row = |y: usize, d_row: &mut [Quantum]| {
        let contrib = &contribs[y];
        let copy_sy = copy_source_coord(y, dst_h, src_h);
        let mut acc = vec![0.0_f64; ch];
        for x in 0..src_w {
            let d_idx = x * ch;
            let copy_idx = (copy_sy * src_w + x) * ch;
            convolve_1d_pixel(
                cfg,
                all_active,
                contrib,
                |sy| {
                    let s_idx = (sy * src_w + x) * ch;
                    &src[s_idx..s_idx + ch]
                },
                &src[copy_idx..copy_idx + ch],
                &mut acc,
                &mut d_row[d_idx..d_idx + ch],
            );
        }
    };
    if parallel {
        dst.par_chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, d_row)| process_row(y, d_row));
    } else {
        dst.chunks_exact_mut(row_stride)
            .enumerate()
            .for_each(|(y, d_row)| process_row(y, d_row));
    }
    dst
}

/// 지정한 크기(`dst_w` x `dst_h`)와 필터, 블러 계수로 이미지를 리사이즈합니다(멀티스레드).
pub fn resize_image(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
    blur: f64,
) -> Result<Image> {
    resize_image_impl(image, dst_w, dst_h, filter, blur, true)
}

/// 지정한 크기(`dst_w` x `dst_h`)와 필터, 블러 계수로 이미지를 리사이즈합니다(단일 스레드).
pub fn resize_image_single(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
    blur: f64,
) -> Result<Image> {
    resize_image_impl(image, dst_w, dst_h, filter, blur, false)
}

pub(crate) struct ResizePlan {
    pub(crate) alpha_idx: Option<usize>,
    pub(crate) blend_alpha: bool,
    pub(crate) active: Vec<bool>,
    pub(crate) h_contribs: Vec<AxisContributions>,
    pub(crate) v_contribs: Vec<AxisContributions>,
    pub(crate) horizontal_first: bool,
}

/// Returns `None` when the resize is an identity copy of the source image.
pub(crate) fn plan_resize(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
    blur: f64,
) -> Result<Option<ResizePlan>> {
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    if blur <= 0.0 || !blur.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "invalid resize blur {blur}"
        )));
    }

    let (src_w, src_h) = (image.width(), image.height());
    if filter == FilterType::Undefined && dst_w == src_w && dst_h == src_h {
        return Ok(None);
    }
    let chosen = if filter == FilterType::Undefined {
        default_filter_for(src_w, src_h, dst_w, dst_h)
    } else {
        filter
    };
    let rf = acquire_resize_filter(chosen, blur);
    let ch = image.channels();
    let alpha_idx = image.alpha_channel_index();
    let blend_alpha = image.alpha_trait() == crate::image::AlphaTrait::Blend
        && alpha_idx.is_some_and(|ai| {
            image
                .channel_traits()
                .get(ai)
                .is_some_and(|t| t.contains(PixelTrait::BLEND) && t.contains(PixelTrait::UPDATE))
        });
    let active: Vec<bool> = (0..ch).map(|c| should_update_channel(image, c)).collect();

    Ok(Some(ResizePlan {
        alpha_idx,
        blend_alpha,
        active,
        h_contribs: build_contributions(src_w, dst_w, &rf),
        v_contribs: build_contributions(src_h, dst_h, &rf),
        // Minimize the intermediate pixel count; vertical first on ties, matching ImageMagick.
        horizontal_first: dst_w * (src_h + dst_h) < dst_h * (src_w + dst_w),
    }))
}

fn resize_image_impl(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    filter: FilterType,
    blur: f64,
    parallel: bool,
) -> Result<Image> {
    let Some(plan) = plan_resize(image, dst_w, dst_h, filter, blur)? else {
        return Ok(image.clone());
    };
    let (src_w, src_h) = (image.width(), image.height());
    let first_cfg = ConvolveConfig {
        ch: image.channels(),
        alpha_idx: plan.alpha_idx,
        blend_alpha: plan.blend_alpha,
        clamp_output: false,
        active: &plan.active,
    };
    let final_cfg = ConvolveConfig {
        clamp_output: true,
        ..first_cfg
    };
    let (h_contribs, v_contribs) = (&plan.h_contribs, &plan.v_contribs);
    let final_buf = if plan.horizontal_first {
        let inter = convolve_horizontal(
            image.pixels(),
            src_w,
            src_h,
            dst_w,
            &first_cfg,
            h_contribs,
            parallel,
        );
        convolve_vertical(
            &inter, dst_w, src_h, dst_h, &final_cfg, v_contribs, parallel,
        )
    } else {
        let inter = convolve_vertical(
            image.pixels(),
            src_w,
            src_h,
            dst_h,
            &first_cfg,
            v_contribs,
            parallel,
        );
        convolve_horizontal(
            &inter, src_w, dst_h, dst_w, &final_cfg, h_contribs, parallel,
        )
    };
    finish_resize(image, dst_w, dst_h, final_buf)
}

/// Applies the source write mask (if any) and wraps the filtered buffer into an image.
/// Masked destination pixels are blended back toward the nearest unfiltered source pixel.
pub(crate) fn finish_resize(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    mut final_buf: Vec<Quantum>,
) -> Result<Image> {
    let (src_w, src_h) = (image.width(), image.height());
    let ch = image.channels();
    let mut out_write_mask = None;
    if let Some(src_mask) = image.write_mask() {
        let mut dst_mask = Vec::with_capacity(dst_w * dst_h);
        let src_px = image.pixels();
        for y in 0..dst_h {
            let sy = copy_source_coord(y, dst_h, src_h);
            for x in 0..dst_w {
                let sx = copy_source_coord(x, dst_w, src_w);
                let m = src_mask[sy * src_w + sx];
                dst_mask.push(m);
                let s_idx = (sy * src_w + sx) * ch;
                let d_idx = (y * dst_w + x) * ch;
                if m <= 0.0 {
                    final_buf[d_idx..d_idx + ch].copy_from_slice(&src_px[s_idx..s_idx + ch]);
                } else if m < QUANTUM_RANGE_F64 as Quantum {
                    let alpha = f64::from(m) / QUANTUM_RANGE_F64;
                    for c in 0..ch {
                        let orig = f64::from(src_px[s_idx + c]);
                        let filt = f64::from(final_buf[d_idx + c]);
                        final_buf[d_idx + c] = (orig + alpha * (filt - orig)) as Quantum;
                    }
                }
            }
        }
        out_write_mask = Some(dst_mask);
    }

    let mut out = image.with_new_pixels(dst_w, dst_h, final_buf)?;
    if out_write_mask.is_some() {
        out.set_write_mask(out_write_mask)?;
    }
    Ok(out)
}

/// ImageMagick 기하 문자열(`"320x240"`, `"200x200^"` 등)을 해석해 이미지를 리사이즈합니다.
pub fn resize_image_geometry(
    image: &Image,
    spec: &str,
    filter: FilterType,
    blur: f64,
) -> Result<Image> {
    let (_, rect) = parse_meta_geometry(spec, image.width(), image.height())?;
    resize_image(image, rect.width, rect.height, filter, blur)
}

/// 목표 DPI(`x_resolution`, `y_resolution`)에 맞춰 이미지 해상도와 픽셀 크기를 재계산합니다.
pub fn resample_image(
    image: &Image,
    x_resolution: f64,
    y_resolution: f64,
    filter: FilterType,
) -> Result<Image> {
    if x_resolution <= 0.0
        || y_resolution <= 0.0
        || !x_resolution.is_finite()
        || !y_resolution.is_finite()
    {
        return Err(Error::InvalidArgument("target DPI must be positive".into()));
    }
    let src_res = image.resolution();
    let src_x = if src_res.x > 0.0 { src_res.x } else { 72.0 };
    let src_y = if src_res.y > 0.0 { src_res.y } else { 72.0 };
    let dst_w = ((image.width() as f64 * x_resolution / src_x) + 0.5)
        .floor()
        .max(1.0) as usize;
    let dst_h = ((image.height() as f64 * y_resolution / src_y) + 0.5)
        .floor()
        .max(1.0) as usize;
    let mut out = resize_image(image, dst_w, dst_h, filter, 1.0)?;
    let mut res = out.resolution();
    res.x = x_resolution;
    res.y = y_resolution;
    out.set_resolution(res);
    Ok(out)
}

/// 빠른 썸네일 생성을 위해 큰 이미지는 사전 축소(sample) 후 필터 리사이즈를 적용하고 프로필을 정리합니다.
pub fn thumbnail_image(image: &Image, dst_w: usize, dst_h: usize) -> Result<Image> {
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }
    let pre_w = dst_w * 5;
    let pre_h = dst_h * 5;
    let mut out = if image.width() > pre_w && image.height() > pre_h {
        let sampled = sample_image(image, pre_w, pre_h)?;
        resize_image(&sampled, dst_w, dst_h, FilterType::Undefined, 1.0)?
    } else {
        resize_image(image, dst_w, dst_h, FilterType::Undefined, 1.0)?
    };
    out.strip();
    Ok(out)
}
