//! 픽셀 보간 없이 수행되는 무손실 기하 변환(반전, 90도 단위 회전, 크롭, 타일 분할, 여백 확장, 트림 등)을 제공합니다.

use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::geometry::{
    GeometryFlags, GravityType, RectangleInfo, gravity_adjust_geometry, parse_geometry,
    parse_gravity_geometry, parse_region_geometry,
};
use crate::image::{Image, ImageList, Orientation, Rectangle};
use crate::quantum::{QUANTUM_RANGE_F64, Quantum};

fn remap_pixels_impl<F>(
    image: &Image,
    dst_w: usize,
    dst_h: usize,
    parallel: bool,
    map_src: F,
) -> Result<Image>
where
    F: Fn(usize, usize) -> (usize, usize) + Sync,
{
    let ch = image.channels();
    let src_w = image.width();
    let src = image.pixels();
    let mut dst = vec![0.0; dst_w * dst_h * ch];
    let row_stride = dst_w * ch;
    let process_row = |y: usize, d_row: &mut [Quantum]| {
        for x in 0..dst_w {
            let (sx, sy) = map_src(x, y);
            let s_idx = (sy * src_w + sx) * ch;
            let d_idx = x * ch;
            d_row[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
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
    let mut out = image.with_new_pixels(dst_w, dst_h, dst)?;
    out.set_page(Rectangle::new(dst_w, dst_h, image.page().x, image.page().y));
    Ok(out)
}

fn remap_pixels<F>(image: &Image, dst_w: usize, dst_h: usize, map_src: F) -> Result<Image>
where
    F: Fn(usize, usize) -> (usize, usize) + Sync,
{
    remap_pixels_impl(image, dst_w, dst_h, true, map_src)
}

/// 90도 배수 회전의 공통 구현입니다(`parallel`로 멀티스레드 여부를 제어합니다).
fn integral_rotate_impl(image: &Image, degrees: isize, parallel: bool) -> Result<Image> {
    if degrees.rem_euclid(90) != 0 {
        return Err(Error::InvalidArgument(format!(
            "integral_rotate_image requires a multiple of 90 degrees, got {degrees}"
        )));
    }
    let w = image.width();
    let h = image.height();
    match degrees.rem_euclid(360) {
        0 => Ok(image.clone()),
        90 => remap_pixels_impl(image, h, w, parallel, |x, y| (y, h - 1 - x)),
        180 => remap_pixels_impl(image, w, h, parallel, |x, y| (w - 1 - x, h - 1 - y)),
        270 => remap_pixels_impl(image, h, w, parallel, |x, y| (w - 1 - y, x)),
        _ => unreachable!(),
    }
}

/// 이미지를 상하 반전합니다(단일 스레드 버전).
pub fn flip_image_single(image: &Image) -> Result<Image> {
    let h = image.height();
    remap_pixels_impl(image, image.width(), h, false, |x, y| (x, h - 1 - y))
}

/// 이미지를 좌우 반전합니다(단일 스레드 버전).
pub fn flop_image_single(image: &Image) -> Result<Image> {
    let w = image.width();
    remap_pixels_impl(image, w, image.height(), false, |x, y| (w - 1 - x, y))
}

/// 이미지를 90도 배수로 무손실 회전합니다(단일 스레드 버전).
pub fn integral_rotate_image_single(image: &Image, degrees: isize) -> Result<Image> {
    integral_rotate_impl(image, degrees, false)
}

/// 이미지를 상하 반전합니다.
pub fn flip_image(image: &Image) -> Result<Image> {
    let h = image.height();
    remap_pixels(image, image.width(), h, |x, y| (x, h - 1 - y))
}

/// 이미지를 좌우 반전합니다.
pub fn flop_image(image: &Image) -> Result<Image> {
    let w = image.width();
    remap_pixels(image, w, image.height(), |x, y| (w - 1 - x, y))
}

/// 이미지를 주대각선 기준으로 전치(transpose)합니다.
pub fn transpose_image(image: &Image) -> Result<Image> {
    remap_pixels(image, image.height(), image.width(), |x, y| (y, x))
}

/// 이미지를 부대각선 기준으로 반전(transverse)합니다.
pub fn transverse_image(image: &Image) -> Result<Image> {
    let w = image.width();
    let h = image.height();
    remap_pixels(image, h, w, |x, y| (w - 1 - y, h - 1 - x))
}

/// 이미지를 90도 배수(0, 90, 180, 270 등)로 무손실 회전합니다.
pub fn integral_rotate_image(image: &Image, degrees: isize) -> Result<Image> {
    integral_rotate_impl(image, degrees, true)
}

/// EXIF Orientation 태그에 따라 이미지를 정방향(`Orientation::TopLeft`)으로 자동 회전·반전합니다.
pub fn auto_orient_image(image: &Image) -> Result<Image> {
    let mut out = match image.orientation() {
        Orientation::Undefined | Orientation::TopLeft => image.clone(),
        Orientation::TopRight => flop_image(image)?,
        Orientation::BottomRight => integral_rotate_image(image, 180)?,
        Orientation::BottomLeft => flip_image(image)?,
        Orientation::LeftTop => transpose_image(image)?,
        Orientation::RightTop => integral_rotate_image(image, 90)?,
        Orientation::RightBottom => transverse_image(image)?,
        Orientation::LeftBottom => integral_rotate_image(image, 270)?,
    };
    out.set_orientation(Orientation::TopLeft);
    Ok(out)
}

fn copy_rect_pixels(
    image: &Image,
    rx: usize,
    ry: usize,
    rw: usize,
    rh: usize,
) -> Result<Vec<Quantum>> {
    let ch = image.channels();
    let src_w = image.width();
    let src = image.pixels();
    let mut dst = Vec::with_capacity(rw * rh * ch);
    for y in ry..ry + rh {
        let row_start = (y * src_w + rx) * ch;
        dst.extend_from_slice(&src[row_start..row_start + rw * ch]);
    }
    Ok(dst)
}

fn clip_region(
    rect: RectangleInfo,
    img_w: usize,
    img_h: usize,
) -> Option<(usize, usize, usize, usize, isize, isize)> {
    let x0 = rect.x.max(0);
    let y0 = rect.y.max(0);
    let x1 = (rect.x + rect.width as isize).min(img_w as isize);
    let y1 = (rect.y + rect.height as isize).min(img_h as isize);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    Some((
        x0 as usize,
        y0 as usize,
        (x1 - x0) as usize,
        (y1 - y0) as usize,
        x0,
        y0,
    ))
}

/// 기하 문자열과 `gravity` 기준으로 이미지 일부 영역을 잘라냅니다.
pub fn crop_image(image: &Image, spec: &str, gravity: GravityType) -> Result<Image> {
    let rect = parse_gravity_geometry(gravity, spec, image.width(), image.height())?;
    let (rx, ry, rw, rh, page_x, page_y) = clip_region(rect, image.width(), image.height())
        .ok_or_else(|| {
            Error::InvalidArgument(format!("crop region '{spec}' is outside image bounds"))
        })?;
    let data = copy_rect_pixels(image, rx, ry, rw, rh)?;
    let mut out = image.with_new_pixels(rw, rh, data)?;
    let page_w = image.page().width.max(rw);
    let page_h = image.page().height.max(rh);
    out.set_page(Rectangle::new(page_w, page_h, page_x, page_y));
    Ok(out)
}

/// 기하 문자열에 지정한 타일 크기(픽셀 또는 `%`)로 이미지를 격자 분할합니다.
pub fn crop_image_to_tiles(image: &Image, spec: &str) -> Result<ImageList> {
    let (flags, info) = parse_geometry(spec)?;
    let (img_w, img_h) = (image.width(), image.height());
    let (tile_w, tile_h) = if flags.contains(GeometryFlags::PERCENT_VALUE) {
        let pw = if flags.contains(GeometryFlags::WIDTH_VALUE) {
            info.rho
        } else {
            100.0
        };
        let ph = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
            info.sigma
        } else if flags.contains(GeometryFlags::SEPARATOR_VALUE) {
            100.0
        } else {
            pw
        };
        if pw <= 0.0 || ph <= 0.0 {
            return Err(Error::InvalidArgument(format!(
                "invalid tile percent '{spec}'"
            )));
        }
        (
            ((img_w as f64 * pw / 100.0) + 0.5).floor().max(1.0) as usize,
            ((img_h as f64 * ph / 100.0) + 0.5).floor().max(1.0) as usize,
        )
    } else {
        let (_, r) = parse_region_geometry(spec, img_w, img_h)?;
        (r.width.max(1), r.height.max(1))
    };

    let mut list = Vec::new();
    let mut y = 0usize;
    while y < img_h {
        let h = tile_h.min(img_h - y);
        let mut x = 0usize;
        while x < img_w {
            let w = tile_w.min(img_w - x);
            let data = copy_rect_pixels(image, x, y, w, h)?;
            let mut tile = image.with_new_pixels(w, h, data)?;
            tile.set_page(Rectangle::new(img_w, img_h, x as isize, y as isize));
            list.push(tile);
            x += tile_w;
        }
        y += tile_h;
    }
    Ok(list)
}

/// 지정한 사각형 영역(`rect`)을 경계 클리핑 없이 엄격하게 추출합니다.
pub fn excerpt_image(image: &Image, rect: RectangleInfo) -> Result<Image> {
    if rect.x < 0
        || rect.y < 0
        || rect.width == 0
        || rect.height == 0
        || (rect.x as usize) + rect.width > image.width()
        || (rect.y as usize) + rect.height > image.height()
    {
        return Err(Error::OutOfBounds {
            x: rect.x,
            y: rect.y,
            width: image.width(),
            height: image.height(),
        });
    }
    let data = copy_rect_pixels(
        image,
        rect.x as usize,
        rect.y as usize,
        rect.width,
        rect.height,
    )?;
    image.with_new_pixels(rect.width, rect.height, data)
}

/// 지정한 캔버스 크기로 이미지를 확장(또는 축소)하고 남는 영역을 배경색으로 채웁니다.
pub fn extent_image(image: &Image, spec: &str, gravity: GravityType) -> Result<Image> {
    let (_, mut rect) = parse_region_geometry(spec, image.width(), image.height())?;
    if rect.width == 0 || rect.height == 0 {
        return Err(Error::InvalidDimensions {
            width: rect.width,
            height: rect.height,
        });
    }
    // Gravity positions the source image inside the new extent canvas
    let mut pos = RectangleInfo::new(image.width(), image.height(), -rect.x, -rect.y);
    if gravity != GravityType::Undefined && gravity != GravityType::NorthWest {
        let mut g_rect = RectangleInfo::new(image.width(), image.height(), rect.x, rect.y);
        gravity_adjust_geometry(rect.width, rect.height, gravity, &mut g_rect);
        pos.x = g_rect.x;
        pos.y = g_rect.y;
    }
    rect.x = pos.x;
    rect.y = pos.y;

    let ch = image.channels();
    let bg_px = image.background_pixel();
    let mut dst = Vec::with_capacity(rect.width * rect.height * ch);
    for _ in 0..rect.width * rect.height {
        dst.extend_from_slice(&bg_px);
    }

    let src = image.pixels();
    let src_w = image.width();
    let src_h = image.height();
    for sy in 0..src_h {
        let dy = sy as isize + pos.y;
        if dy < 0 || (dy as usize) >= rect.height {
            continue;
        }
        for sx in 0..src_w {
            let dx = sx as isize + pos.x;
            if dx < 0 || (dx as usize) >= rect.width {
                continue;
            }
            let s_idx = (sy * src_w + sx) * ch;
            let d_idx = ((dy as usize) * rect.width + (dx as usize)) * ch;
            dst[d_idx..d_idx + ch].copy_from_slice(&src[s_idx..s_idx + ch]);
        }
    }

    image.with_new_pixels(rect.width, rect.height, dst)
}

/// 지정한 영역의 행과 열을 제거하고 나머지 픽셀을 이어 붙입니다.
pub fn chop_image(image: &Image, spec: &str, gravity: GravityType) -> Result<Image> {
    let (flags, info) = parse_geometry(spec)?;
    let chop_w = if flags.contains(GeometryFlags::WIDTH_VALUE) {
        info.rho.round().max(0.0) as usize
    } else {
        0
    };
    let chop_h = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
        info.sigma.round().max(0.0) as usize
    } else {
        0
    };
    let mut region = RectangleInfo::new(
        chop_w,
        chop_h,
        if flags.contains(GeometryFlags::X_VALUE) {
            info.xi.round() as isize
        } else {
            0
        },
        if flags.contains(GeometryFlags::Y_VALUE) {
            info.psi.round() as isize
        } else {
            0
        },
    );
    gravity_adjust_geometry(image.width(), image.height(), gravity, &mut region);

    let x0 = region.x.max(0) as usize;
    let y0 = region.y.max(0) as usize;
    let x1 = (region.x + region.width as isize).clamp(0, image.width() as isize) as usize;
    let y1 = (region.y + region.height as isize).clamp(0, image.height() as isize) as usize;
    let removed_w = x1.saturating_sub(x0);
    let removed_h = y1.saturating_sub(y0);
    let dst_w = image.width().saturating_sub(removed_w);
    let dst_h = image.height().saturating_sub(removed_h);
    if dst_w == 0 || dst_h == 0 {
        return Err(Error::InvalidDimensions {
            width: dst_w,
            height: dst_h,
        });
    }

    let ch = image.channels();
    let src = image.pixels();
    let src_w = image.width();
    let mut dst = Vec::with_capacity(dst_w * dst_h * ch);
    for sy in 0..image.height() {
        if sy >= y0 && sy < y1 {
            continue;
        }
        for sx in 0..src_w {
            if sx >= x0 && sx < x1 {
                continue;
            }
            let idx = (sy * src_w + sx) * ch;
            dst.extend_from_slice(&src[idx..idx + ch]);
        }
    }
    image.with_new_pixels(dst_w, dst_h, dst)
}

/// 지정한 위치에 배경색으로 채워진 행과 열을 삽입합니다.
pub fn splice_image(image: &Image, spec: &str, gravity: GravityType) -> Result<Image> {
    let (flags, info) = parse_geometry(spec)?;
    let add_w = if flags.contains(GeometryFlags::WIDTH_VALUE) {
        info.rho.round().max(0.0) as usize
    } else {
        0
    };
    let add_h = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
        info.sigma.round().max(0.0) as usize
    } else {
        0
    };
    let mut region = RectangleInfo::new(
        0,
        0,
        if flags.contains(GeometryFlags::X_VALUE) {
            info.xi.round() as isize
        } else {
            0
        },
        if flags.contains(GeometryFlags::Y_VALUE) {
            info.psi.round() as isize
        } else {
            0
        },
    );
    gravity_adjust_geometry(
        image.width() + add_w,
        image.height() + add_h,
        gravity,
        &mut region,
    );
    let splice_x = region.x.clamp(0, image.width() as isize) as usize;
    let splice_y = region.y.clamp(0, image.height() as isize) as usize;
    let dst_w = image.width() + add_w;
    let dst_h = image.height() + add_h;

    let ch = image.channels();
    let bg_px = image.background_pixel();
    let src = image.pixels();
    let src_w = image.width();
    let mut dst = Vec::with_capacity(dst_w * dst_h * ch);
    for dy in 0..dst_h {
        if dy >= splice_y && dy < splice_y + add_h {
            for _ in 0..dst_w {
                dst.extend_from_slice(&bg_px);
            }
            continue;
        }
        let sy = if dy < splice_y { dy } else { dy - add_h };
        for dx in 0..dst_w {
            if dx >= splice_x && dx < splice_x + add_w {
                dst.extend_from_slice(&bg_px);
            } else {
                let sx = if dx < splice_x { dx } else { dx - add_w };
                let idx = (sy * src_w + sx) * ch;
                dst.extend_from_slice(&src[idx..idx + ch]);
            }
        }
    }
    image.with_new_pixels(dst_w, dst_h, dst)
}

/// 이미지의 상하좌우 가장자리에서 지정한 픽셀(또는 `%`)만큼 대칭으로 깎아냅니다.
pub fn shave_image(image: &Image, spec: &str) -> Result<Image> {
    let (flags, info) = parse_geometry(spec)?;
    let (shave_w, shave_h) = if flags.contains(GeometryFlags::PERCENT_VALUE) {
        let pw = if flags.contains(GeometryFlags::WIDTH_VALUE) {
            info.rho
        } else {
            0.0
        };
        let ph = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
            info.sigma
        } else {
            pw
        };
        (
            (image.width() as f64 * pw / 100.0).round() as usize,
            (image.height() as f64 * ph / 100.0).round() as usize,
        )
    } else {
        let w = if flags.contains(GeometryFlags::WIDTH_VALUE) {
            info.rho.round().max(0.0) as usize
        } else {
            0
        };
        let h = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
            info.sigma.round().max(0.0) as usize
        } else {
            w
        };
        (w, h)
    };

    if shave_w * 2 >= image.width() || shave_h * 2 >= image.height() {
        return Err(Error::InvalidDimensions {
            width: image.width().saturating_sub(shave_w * 2),
            height: image.height().saturating_sub(shave_h * 2),
        });
    }
    let dst_w = image.width() - shave_w * 2;
    let dst_h = image.height() - shave_h * 2;
    let data = copy_rect_pixels(image, shave_w, shave_h, dst_w, dst_h)?;
    image.with_new_pixels(dst_w, dst_h, data)
}

/// 이미지를 `(x_offset, y_offset)`만큼 순환 이동(wrap-around roll)합니다.
pub fn roll_image(image: &Image, x_offset: isize, y_offset: isize) -> Result<Image> {
    let w = image.width() as isize;
    let h = image.height() as isize;
    remap_pixels(image, image.width(), image.height(), |x, y| {
        let sx = (x as isize - x_offset).rem_euclid(w) as usize;
        let sy = (y as isize - y_offset).rem_euclid(h) as usize;
        (sx, sy)
    })
}

pub fn roll_image_geometry(image: &Image, spec: &str) -> Result<Image> {
    let (_, info) = parse_geometry(spec)?;
    roll_image(image, info.xi.round() as isize, info.psi.round() as isize)
}

fn pixels_within_fuzz(a: &[Quantum], b: &[Quantum], fuzz_sq: f64) -> bool {
    let mut dist_sq = 0.0_f64;
    for (&va, &vb) in a.iter().zip(b.iter()) {
        let d = (f64::from(va) - f64::from(vb)) / QUANTUM_RANGE_F64;
        dist_sq += d * d;
    }
    dist_sq <= fuzz_sq * (a.len() as f64)
}

/// 좌상단 모서리 색상과 `fuzz_percent` 허용 오차 이내인 바깥 테두리를 자동으로 잘라냅니다.
pub fn trim_image(image: &Image, fuzz_percent: f64) -> Result<Image> {
    let (w, h) = (image.width(), image.height());
    let fuzz_norm = (fuzz_percent / 100.0).clamp(0.0, 1.0);
    let fuzz_sq = fuzz_norm * fuzz_norm;
    let ch = image.channels();
    let src = image.pixels();
    let px = |x: usize, y: usize| -> &[Quantum] {
        let idx = (y * w + x) * ch;
        &src[idx..idx + ch]
    };

    // ImageMagick checks background against corners; top-left is primary reference
    let bg = px(0, 0);
    let mut min_x = w;
    let mut min_y = h;
    let mut max_x = 0usize;
    let mut max_y = 0usize;

    for y in 0..h {
        for x in 0..w {
            if !pixels_within_fuzz(px(x, y), bg, fuzz_sq) {
                if x < min_x {
                    min_x = x;
                }
                if y < min_y {
                    min_y = y;
                }
                if x > max_x {
                    max_x = x;
                }
                if y > max_y {
                    max_y = y;
                }
            }
        }
    }

    if min_x >= w || min_y >= h {
        return Err(Error::InvalidDimensions {
            width: 0,
            height: 0,
        });
    }
    let dst_w = max_x - min_x + 1;
    let dst_h = max_y - min_y + 1;
    let data = copy_rect_pixels(image, min_x, min_y, dst_w, dst_h)?;
    let mut out = image.with_new_pixels(dst_w, dst_h, data)?;
    out.set_page(Rectangle::new(w, h, min_x as isize, min_y as isize));
    Ok(out)
}
