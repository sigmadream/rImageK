//! ImageMagick 스타일의 기하(geometry) 문자열(`"320x240^"`, `"50%x50%"`, `"100x100+10-5"` 등)과
//! 아핀 행렬 문자열, 중력(gravity) 기반 영역 배치 계산을 제공합니다.

use crate::error::{Error, Result};
use crate::image::Rectangle;

/// `Rectangle`의 ImageMagick 호환 별칭입니다.
pub type RectangleInfo = Rectangle;

/// 2차원 정수 좌표 오프셋(`x`, `y`)입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OffsetInfo {
    pub x: isize,
    pub y: isize,
}

/// 2차원 아핀 변환 행렬(`sx, rx, ry, sy, tx, ty`)입니다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AffineMatrix {
    pub sx: f64,
    pub rx: f64,
    pub ry: f64,
    pub sy: f64,
    pub tx: f64,
    pub ty: f64,
}

impl Default for AffineMatrix {
    fn default() -> Self {
        Self {
            sx: 1.0,
            rx: 0.0,
            ry: 0.0,
            sy: 1.0,
            tx: 0.0,
            ty: 0.0,
        }
    }
}

/// 기하 문자열에 포함된 항목과 수식자(`%`, `!`, `<`, `>`, `^`, `@` 등)를 나타내는 비트 플래그입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GeometryFlags(u32);

impl GeometryFlags {
    pub const NO_VALUE: Self = Self(0);
    pub const X_VALUE: Self = Self(1 << 0);
    pub const Y_VALUE: Self = Self(1 << 1);
    pub const WIDTH_VALUE: Self = Self(1 << 2);
    pub const HEIGHT_VALUE: Self = Self(1 << 3);
    pub const ALL_VALUES: Self = Self(0x0F);
    pub const X_NEGATIVE: Self = Self(1 << 4);
    pub const Y_NEGATIVE: Self = Self(1 << 5);
    pub const PERCENT_VALUE: Self = Self(1 << 6);
    pub const ASPECT_VALUE: Self = Self(1 << 7);
    pub const LESS_VALUE: Self = Self(1 << 8);
    pub const GREATER_VALUE: Self = Self(1 << 9);
    pub const MINIMUM_VALUE: Self = Self(1 << 10);
    pub const AREA_VALUE: Self = Self(1 << 11);
    pub const DECIMAL_VALUE: Self = Self(1 << 12);
    pub const SEPARATOR_VALUE: Self = Self(1 << 13);
    pub const APPROXIMATE_VALUE: Self = Self(1 << 14);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub fn insert(&mut self, other: Self) {
        self.0 |= other.0;
    }
}

/// 파싱된 기하 문자열의 원시 숫자 값(너비 `rho`, 높이 `sigma`, 오프셋 `xi`/`psi`)을 담습니다.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct GeometryInfo {
    pub rho: f64,
    pub sigma: f64,
    pub xi: f64,
    pub psi: f64,
    pub chi: f64,
}

/// 캔버스 내에서 영역을 정렬할 기준 위치(9방향)입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GravityType {
    #[default]
    Undefined,
    NorthWest,
    North,
    NorthEast,
    West,
    Center,
    East,
    SouthWest,
    South,
    SouthEast,
}

fn parse_finite_f64(text: &str, full_spec: &str) -> Result<f64> {
    let val = text.parse::<f64>().map_err(|_| {
        Error::InvalidArgument(format!("invalid geometry number '{text}' in '{full_spec}'"))
    })?;
    if !val.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "non-finite geometry number '{text}' in '{full_spec}'"
        )));
    }
    Ok(val)
}

fn parse_number_token(bytes: &[u8], pos: &mut usize, full_spec: &str) -> Result<(f64, bool)> {
    let start = *pos;
    let mut has_dot = false;
    let mut has_digit = false;
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b.is_ascii_digit() {
            has_digit = true;
            *pos += 1;
        } else if b == b'.' && !has_dot {
            has_dot = true;
            *pos += 1;
        } else {
            break;
        }
    }
    if !has_digit {
        return Err(Error::InvalidArgument(format!(
            "expected number in geometry '{full_spec}'"
        )));
    }
    let slice = std::str::from_utf8(&bytes[start..*pos])
        .map_err(|_| Error::InvalidArgument("non-UTF8 geometry".into()))?;
    let val = parse_finite_f64(slice, full_spec)?;
    Ok((val, has_dot))
}

fn parse_signed_offset(
    bytes: &[u8],
    pos: &mut usize,
    full_spec: &str,
) -> Result<(f64, bool, bool)> {
    let sign = bytes[*pos];
    let negative = sign == b'-';
    *pos += 1;
    let (mag, has_dot) = parse_number_token(bytes, pos, full_spec)?;
    let val = if negative { -mag } else { mag };
    Ok((val, negative, has_dot))
}

/// ImageMagick 기하 문자열을 플래그(`GeometryFlags`)와 원시 수치(`GeometryInfo`)로 파싱합니다.
pub fn parse_geometry(spec: &str) -> Result<(GeometryFlags, GeometryInfo)> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "geometry string cannot be empty".into(),
        ));
    }
    let bytes = trimmed.as_bytes();
    let mut pos = 0usize;
    let mut flags = GeometryFlags::NO_VALUE;
    let mut info = GeometryInfo::default();

    // Optional leading width (must NOT start with '+' or '-'; leading sign means offset-only)
    if pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
        let (w, has_dot) = parse_number_token(bytes, &mut pos, trimmed)?;
        info.rho = w;
        flags.insert(GeometryFlags::WIDTH_VALUE);
        if has_dot {
            flags.insert(GeometryFlags::DECIMAL_VALUE);
        }
        if pos < bytes.len() && bytes[pos] == b'%' {
            flags.insert(GeometryFlags::PERCENT_VALUE);
            pos += 1;
        }
    }

    // Optional 'x' / 'X' separator + optional height
    if pos < bytes.len() && matches!(bytes[pos], b'x' | b'X') {
        flags.insert(GeometryFlags::SEPARATOR_VALUE);
        pos += 1;
        if pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
            let (h, has_dot) = parse_number_token(bytes, &mut pos, trimmed)?;
            info.sigma = h;
            flags.insert(GeometryFlags::HEIGHT_VALUE);
            if has_dot {
                flags.insert(GeometryFlags::DECIMAL_VALUE);
            }
            if pos < bytes.len() && bytes[pos] == b'%' {
                flags.insert(GeometryFlags::PERCENT_VALUE);
                pos += 1;
            }
        } else if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
            return Err(Error::InvalidArgument(format!(
                "missing height after 'x' in geometry '{trimmed}'"
            )));
        }
    }

    // Optional X offset
    if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
        let (x, neg, has_dot) = parse_signed_offset(bytes, &mut pos, trimmed)?;
        info.xi = x;
        flags.insert(GeometryFlags::X_VALUE);
        if neg {
            flags.insert(GeometryFlags::X_NEGATIVE);
        }
        if has_dot {
            flags.insert(GeometryFlags::DECIMAL_VALUE);
        }
    }

    // Optional Y offset
    if pos < bytes.len() && matches!(bytes[pos], b'+' | b'-') {
        let (y, neg, has_dot) = parse_signed_offset(bytes, &mut pos, trimmed)?;
        info.psi = y;
        flags.insert(GeometryFlags::Y_VALUE);
        if neg {
            flags.insert(GeometryFlags::Y_NEGATIVE);
        }
        if has_dot {
            flags.insert(GeometryFlags::DECIMAL_VALUE);
        }
    }

    // Trailing modifier flags
    while pos < bytes.len() {
        match bytes[pos] {
            b'%' => flags.insert(GeometryFlags::PERCENT_VALUE),
            b'!' => flags.insert(GeometryFlags::ASPECT_VALUE),
            b'<' => flags.insert(GeometryFlags::LESS_VALUE),
            b'>' => flags.insert(GeometryFlags::GREATER_VALUE),
            b'^' => flags.insert(GeometryFlags::MINIMUM_VALUE),
            b'@' => flags.insert(GeometryFlags::AREA_VALUE),
            b'~' | b'#' => flags.insert(GeometryFlags::APPROXIMATE_VALUE),
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unexpected character '{}' in geometry '{trimmed}'",
                    other as char
                )));
            }
        }
        pos += 1;
    }

    if flags.bits() == 0 {
        return Err(Error::InvalidArgument(format!(
            "invalid geometry string '{trimmed}'"
        )));
    }

    Ok((flags, info))
}

fn round_size(val: f64, full_spec: &str) -> Result<usize> {
    if !val.is_finite() || val < 0.0 || val > (isize::MAX as f64) {
        return Err(Error::InvalidArgument(format!(
            "geometry dimension out of range in '{full_spec}'"
        )));
    }
    Ok((val + 0.5).floor().max(1.0) as usize)
}

fn round_offset(val: f64, full_spec: &str) -> Result<isize> {
    if !val.is_finite() || val < (isize::MIN as f64) || val > (isize::MAX as f64) {
        return Err(Error::InvalidArgument(format!(
            "geometry offset out of range in '{full_spec}'"
        )));
    }
    Ok(val.round() as isize)
}

/// 면적 기준(`@`) 수식자에 따라 원본 비율을 유지하면서 목표 픽셀 수에 맞는 크기를 계산합니다.
fn resolve_area_dimensions(
    flags: GeometryFlags,
    info: GeometryInfo,
    src_width: usize,
    src_height: usize,
    spec: &str,
) -> Result<(usize, usize)> {
    if !flags.contains(GeometryFlags::WIDTH_VALUE) || info.rho <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "area geometry '@' requires positive pixel count in '{spec}'"
        )));
    }
    let target_area = info.rho;
    let src_w = src_width as f64;
    let src_h = src_height as f64;
    let src_area = src_w * src_h;
    if (flags.contains(GeometryFlags::GREATER_VALUE) && src_area <= target_area)
        || (flags.contains(GeometryFlags::LESS_VALUE) && src_area >= target_area)
    {
        return Ok((src_width, src_height));
    }
    let scale = (target_area / src_area).sqrt();
    Ok((
        round_size(src_w * scale, spec)?,
        round_size(src_h * scale, spec)?,
    ))
}

/// 백분율(`%`) 수식자에 따라 목표 크기를 계산합니다.
fn resolve_percent_dimensions(
    flags: GeometryFlags,
    info: GeometryInfo,
    src_width: usize,
    src_height: usize,
    spec: &str,
) -> Result<(usize, usize)> {
    let has_w = flags.contains(GeometryFlags::WIDTH_VALUE);
    let has_h = flags.contains(GeometryFlags::HEIGHT_VALUE);
    let pct_w = if has_w { info.rho } else { 100.0 };
    let pct_h = if has_h {
        info.sigma
    } else if flags.contains(GeometryFlags::SEPARATOR_VALUE) {
        100.0
    } else {
        pct_w
    };
    if pct_w <= 0.0 || pct_h <= 0.0 {
        return Err(Error::InvalidArgument(format!(
            "percentage geometry must be positive in '{spec}'"
        )));
    }
    Ok((
        round_size(src_width as f64 * pct_w / 100.0, spec)?,
        round_size(src_height as f64 * pct_h / 100.0, spec)?,
    ))
}

/// 명시적 픽셀 크기(`WxH`, `WxH!`, `WxH^`)를 원본 비율 및 수식자에 맞게 해석합니다.
fn resolve_explicit_dimensions(
    flags: GeometryFlags,
    info: GeometryInfo,
    src_width: usize,
    src_height: usize,
    spec: &str,
) -> Result<(usize, usize)> {
    let has_w = flags.contains(GeometryFlags::WIDTH_VALUE);
    let has_h = flags.contains(GeometryFlags::HEIGHT_VALUE);
    let req_w = if has_w { info.rho } else { 0.0 };
    let req_h = if has_h { info.sigma } else { 0.0 };
    if (has_w && (req_w <= 0.0 || req_w > isize::MAX as f64))
        || (has_h && (req_h <= 0.0 || req_h > isize::MAX as f64))
    {
        return Err(Error::InvalidArgument(format!(
            "geometry dimensions out of range in '{spec}'"
        )));
    }

    if flags.contains(GeometryFlags::ASPECT_VALUE) {
        let w = if has_w {
            round_size(req_w, spec)?
        } else {
            src_width
        };
        let h = if has_h {
            round_size(req_h, spec)?
        } else {
            src_height
        };
        return Ok((w, h));
    }

    let src_w = src_width as f64;
    let src_h = src_height as f64;
    let scale_x = if has_w { req_w / src_w } else { f64::INFINITY };
    let scale_y = if has_h { req_h / src_h } else { f64::INFINITY };
    let scale = if flags.contains(GeometryFlags::MINIMUM_VALUE) {
        match (has_w, has_h) {
            (true, true) => scale_x.max(scale_y),
            (true, false) => scale_x,
            (false, true) => scale_y,
            (false, false) => 1.0,
        }
    } else {
        scale_x.min(scale_y)
    };
    Ok((
        round_size(src_w * scale, spec)?,
        round_size(src_h * scale, spec)?,
    ))
}

/// 원본 이미지 크기(`src_width`, `src_height`)와 기하 문자열(`spec`)을 바탕으로 최종 대상 영역을 계산합니다.
pub fn parse_meta_geometry(
    spec: &str,
    src_width: usize,
    src_height: usize,
) -> Result<(GeometryFlags, RectangleInfo)> {
    let (flags, info) = parse_geometry(spec)?;
    let has_w = flags.contains(GeometryFlags::WIDTH_VALUE);
    let has_h = flags.contains(GeometryFlags::HEIGHT_VALUE);

    let x = if flags.contains(GeometryFlags::X_VALUE) {
        round_offset(info.xi, spec)?
    } else {
        0
    };
    let y = if flags.contains(GeometryFlags::Y_VALUE) {
        round_offset(info.psi, spec)?
    } else {
        0
    };

    if src_width == 0 || src_height == 0 {
        return Err(Error::InvalidDimensions {
            width: src_width,
            height: src_height,
        });
    }

    let (mut dst_w, mut dst_h) = if flags.contains(GeometryFlags::AREA_VALUE) {
        resolve_area_dimensions(flags, info, src_width, src_height, spec)?
    } else if flags.contains(GeometryFlags::PERCENT_VALUE) {
        resolve_percent_dimensions(flags, info, src_width, src_height, spec)?
    } else if !has_w && !has_h {
        (src_width, src_height)
    } else {
        resolve_explicit_dimensions(flags, info, src_width, src_height, spec)?
    };

    // `>`(축소 전용) / `<`(확대 전용) 수식자 조건을 만족하지 않으면 원본 크기를 유지합니다.
    if !flags.contains(GeometryFlags::AREA_VALUE) {
        if flags.contains(GeometryFlags::GREATER_VALUE) && src_width <= dst_w && src_height <= dst_h
        {
            dst_w = src_width;
            dst_h = src_height;
        }
        if flags.contains(GeometryFlags::LESS_VALUE) && (src_width >= dst_w || src_height >= dst_h)
        {
            dst_w = src_width;
            dst_h = src_height;
        }
    }

    Ok((flags, RectangleInfo::new(dst_w, dst_h, x, y)))
}

/// 캔버스 크기와 `gravity` 방향에 맞춰 `region`의 `(x, y)` 시작 좌표를 보정합니다.
pub fn gravity_adjust_geometry(
    canvas_width: usize,
    canvas_height: usize,
    gravity: GravityType,
    region: &mut RectangleInfo,
) {
    let dw = canvas_width as isize - region.width as isize;
    let dh = canvas_height as isize - region.height as isize;
    match gravity {
        GravityType::Undefined | GravityType::NorthWest => {}
        GravityType::North => {
            region.x += dw / 2;
        }
        GravityType::NorthEast => {
            region.x = dw - region.x;
        }
        GravityType::West => {
            region.y += dh / 2;
        }
        GravityType::Center => {
            region.x += dw / 2;
            region.y += dh / 2;
        }
        GravityType::East => {
            region.x = dw - region.x;
            region.y += dh / 2;
        }
        GravityType::SouthWest => {
            region.y = dh - region.y;
        }
        GravityType::South => {
            region.x += dw / 2;
            region.y = dh - region.y;
        }
        GravityType::SouthEast => {
            region.x = dw - region.x;
            region.y = dh - region.y;
        }
    }
}

/// 영역 기하 문자열을 파싱하고 `gravity` 정렬을 적용한 사각형 영역을 반환합니다.
pub fn parse_gravity_geometry(
    gravity: GravityType,
    spec: &str,
    width: usize,
    height: usize,
) -> Result<RectangleInfo> {
    let (_, mut region) = parse_region_geometry(spec, width, height)?;
    gravity_adjust_geometry(width, height, gravity, &mut region);
    Ok(region)
}

pub fn parse_page_geometry(
    spec: &str,
    width: usize,
    height: usize,
) -> Result<(GeometryFlags, RectangleInfo)> {
    let (flags, info) = parse_geometry(spec)?;
    let w = if flags.contains(GeometryFlags::WIDTH_VALUE) {
        round_size(info.rho, spec)?
    } else {
        width
    };
    let h = if flags.contains(GeometryFlags::HEIGHT_VALUE) {
        round_size(info.sigma, spec)?
    } else {
        height
    };
    let x = if flags.contains(GeometryFlags::X_VALUE) {
        round_offset(info.xi, spec)?
    } else {
        0
    };
    let y = if flags.contains(GeometryFlags::Y_VALUE) {
        round_offset(info.psi, spec)?
    } else {
        0
    };
    Ok((flags, RectangleInfo::new(w, h, x, y)))
}

pub fn parse_region_geometry(
    spec: &str,
    width: usize,
    height: usize,
) -> Result<(GeometryFlags, RectangleInfo)> {
    let (flags, mut rect) = parse_page_geometry(spec, width, height)?;
    if flags.contains(GeometryFlags::PERCENT_VALUE) {
        let (_, meta) = parse_meta_geometry(spec, width, height)?;
        rect.width = meta.width;
        rect.height = meta.height;
    }
    Ok((flags, rect))
}

/// 6개의 숫자(`sx,rx,ry,sy,tx,ty`)로 구성된 아핀 행렬 문자열을 파싱합니다.
pub fn parse_affine_geometry(spec: &str) -> Result<AffineMatrix> {
    let trimmed = spec.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument(
            "affine geometry cannot be empty".into(),
        ));
    }
    let vals: Vec<f64> = trimmed
        .split([',', ' ', ';'])
        .filter(|s| !s.is_empty())
        .map(|s| parse_finite_f64(s.trim(), trimmed))
        .collect::<Result<Vec<_>>>()?;
    if vals.len() != 6 {
        return Err(Error::InvalidArgument(format!(
            "affine geometry expects 6 values (sx,rx,ry,sy,tx,ty), got {}",
            vals.len()
        )));
    }
    Ok(AffineMatrix {
        sx: vals[0],
        rx: vals[1],
        ry: vals[2],
        sy: vals[3],
        tx: vals[4],
        ty: vals[5],
    })
}
