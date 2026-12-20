//! 채널 맵 문자열(`"RGB"`, `"RGBA"`, `"BGRA"`, `"I"` 등)을 사용해
//! 원시 바이트 버퍼와 `Image` 픽셀 간 가져오기(import)·내보내기(export)를 수행합니다.

use crate::error::{Error, Result};
use crate::image::{Colorspace, Image};
use crate::quantum::{
    QUANTUM_RANGE, Quantum, scale_char_to_quantum, scale_double_to_quantum, scale_float_to_quantum,
    scale_long_to_quantum, scale_quantum_to_char, scale_quantum_to_double, scale_quantum_to_float,
    scale_quantum_to_long, scale_quantum_to_short, scale_short_to_quantum,
};

/// ITU-R BT.709 휘도(intensity) 계산 계수입니다.
const REC709_LUMA_R: f64 = 0.212656;
const REC709_LUMA_G: f64 = 0.715158;
const REC709_LUMA_B: f64 = 0.072186;

/// 원시 픽셀 버퍼에서 각 채널 샘플을 저장하는 숫자 타입입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageType {
    /// 8비트 부호 없는 정수(`u8`)
    Char,
    /// 16비트 부호 없는 정수(`u16`)
    Short,
    /// 32비트 부호 없는 정수(`u32`)
    Long,
    /// 32비트 부동소수점(`f32`)
    Float,
    /// 64비트 부동소수점(`f64`)
    Double,
}

impl StorageType {
    /// 샘플 1개가 차지하는 바이트 크기를 반환합니다.
    #[inline]
    pub const fn byte_size(self) -> usize {
        match self {
            Self::Char => 1,
            Self::Short => 2,
            Self::Long => 4,
            Self::Float => 4,
            Self::Double => 8,
        }
    }
}

/// 채널 맵 문자열의 개별 문자를 표현하는 내부 열거형입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum MapChannel {
    Red,
    Green,
    Blue,
    Alpha,
    Opacity,
    Cyan,
    Magenta,
    Yellow,
    Black,
    Intensity,
    Pad,
}

/// 지정한 직사각형 영역이 이미지 범위 안에 들어오는지 검증합니다.
fn validate_region(image: &Image, x: usize, y: usize, width: usize, height: usize) -> Result<()> {
    if x.checked_add(width).is_none_or(|end| end > image.width())
        || y.checked_add(height).is_none_or(|end| end > image.height())
    {
        return Err(Error::OutOfBounds {
            x: x as isize,
            y: y as isize,
            width: image.width(),
            height: image.height(),
        });
    }
    Ok(())
}

/// 영역 크기와 채널 맵에 필요한 총 바이트 수를 오버플로 없이 계산합니다.
fn compute_buffer_bytes(
    width: usize,
    height: usize,
    map_len: usize,
    sample_size: usize,
) -> Result<usize> {
    width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(map_len))
        .and_then(|n| n.checked_mul(sample_size))
        .ok_or(Error::AllocationOverflow)
}

fn parse_map(map: &str) -> Result<Vec<MapChannel>> {
    if map.is_empty() {
        return Err(Error::InvalidArgument(
            "pixel channel map cannot be empty".into(),
        ));
    }
    let mut channels = Vec::with_capacity(map.len());
    for symbol in map.chars() {
        let mapped = match symbol {
            'R' | 'r' => MapChannel::Red,
            'G' | 'g' => MapChannel::Green,
            'B' | 'b' => MapChannel::Blue,
            'A' | 'a' => MapChannel::Alpha,
            'O' | 'o' => MapChannel::Opacity,
            'C' | 'c' => MapChannel::Cyan,
            'M' | 'm' => MapChannel::Magenta,
            'Y' | 'y' => MapChannel::Yellow,
            'K' | 'k' => MapChannel::Black,
            'I' | 'i' => MapChannel::Intensity,
            'P' | 'p' => MapChannel::Pad,
            other => {
                return Err(Error::InvalidArgument(format!(
                    "unsupported pixel map character: '{other}'"
                )));
            }
        };
        channels.push(mapped);
    }
    Ok(channels)
}

fn read_channel(
    pixel: &[Quantum],
    colorspace: Colorspace,
    has_alpha: bool,
    channel: MapChannel,
) -> Quantum {
    let alpha = if has_alpha {
        *pixel.last().unwrap_or(&QUANTUM_RANGE)
    } else {
        QUANTUM_RANGE
    };
    match channel {
        MapChannel::Red | MapChannel::Cyan => pixel[0],
        MapChannel::Green | MapChannel::Magenta => {
            if pixel.len() > 1 && colorspace != Colorspace::Gray {
                pixel[1]
            } else {
                pixel[0]
            }
        }
        MapChannel::Blue | MapChannel::Yellow => {
            if pixel.len() > 2 && colorspace != Colorspace::Gray {
                pixel[2]
            } else {
                pixel[0]
            }
        }
        MapChannel::Black => {
            if colorspace == Colorspace::Cmyk && pixel.len() >= 4 {
                pixel[3]
            } else {
                0.0
            }
        }
        MapChannel::Alpha => alpha,
        MapChannel::Opacity => QUANTUM_RANGE - alpha,
        MapChannel::Intensity => {
            if colorspace == Colorspace::Gray || pixel.len() == 1 {
                pixel[0]
            } else {
                let r = pixel[0] as f64;
                let g = pixel[1] as f64;
                let b = pixel[2] as f64;
                (REC709_LUMA_R * r + REC709_LUMA_G * g + REC709_LUMA_B * b) as Quantum
            }
        }
        MapChannel::Pad => 0.0,
    }
}

fn write_channel(
    pixel: &mut [Quantum],
    colorspace: Colorspace,
    has_alpha: bool,
    channel: MapChannel,
    value: Quantum,
) {
    match channel {
        MapChannel::Red | MapChannel::Cyan => pixel[0] = value,
        MapChannel::Green | MapChannel::Magenta => {
            if pixel.len() > 1 && colorspace != Colorspace::Gray {
                pixel[1] = value;
            }
        }
        MapChannel::Blue | MapChannel::Yellow => {
            if pixel.len() > 2 && colorspace != Colorspace::Gray {
                pixel[2] = value;
            }
        }
        MapChannel::Black => {
            if colorspace == Colorspace::Cmyk && pixel.len() >= 4 {
                pixel[3] = value;
            }
        }
        MapChannel::Alpha => {
            if has_alpha && let Some(last) = pixel.last_mut() {
                *last = value;
            }
        }
        MapChannel::Opacity => {
            if has_alpha && let Some(last) = pixel.last_mut() {
                *last = QUANTUM_RANGE - value;
            }
        }
        MapChannel::Intensity => {
            if colorspace == Colorspace::Gray || pixel.len() == 1 {
                pixel[0] = value;
            } else {
                let rgb_end = pixel.len().min(3);
                for slot in &mut pixel[..rgb_end] {
                    *slot = value;
                }
            }
        }
        MapChannel::Pad => {}
    }
}

fn encode_sample(out: &mut Vec<u8>, value: Quantum, storage: StorageType) {
    match storage {
        StorageType::Char => out.push(scale_quantum_to_char(value)),
        StorageType::Short => out.extend_from_slice(&scale_quantum_to_short(value).to_ne_bytes()),
        StorageType::Long => out.extend_from_slice(&scale_quantum_to_long(value).to_ne_bytes()),
        StorageType::Float => out.extend_from_slice(&scale_quantum_to_float(value).to_ne_bytes()),
        StorageType::Double => out.extend_from_slice(&scale_quantum_to_double(value).to_ne_bytes()),
    }
}

fn decode_sample(bytes: &[u8], storage: StorageType) -> Quantum {
    match storage {
        StorageType::Char => scale_char_to_quantum(bytes[0]),
        StorageType::Short => scale_short_to_quantum(u16::from_ne_bytes([bytes[0], bytes[1]])),
        StorageType::Long => {
            scale_long_to_quantum(u32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        StorageType::Float => {
            scale_float_to_quantum(f32::from_ne_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
        }
        StorageType::Double => scale_double_to_quantum(f64::from_ne_bytes([
            bytes[0], bytes[1], bytes[2], bytes[3], bytes[4], bytes[5], bytes[6], bytes[7],
        ])),
    }
}

/// 이미지의 `(x, y, width, height)` 영역을 지정한 채널 맵과 `StorageType` 형식의 바이트 벡터로 내보냅니다.
pub fn export_image_pixels(
    image: &Image,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    map: &str,
    storage: StorageType,
) -> Result<Vec<u8>> {
    validate_region(image, x, y, width, height)?;
    let parsed_map = parse_map(map)?;
    let total_bytes = compute_buffer_bytes(width, height, parsed_map.len(), storage.byte_size())?;
    let mut out = Vec::with_capacity(total_bytes);
    let colorspace = image.colorspace();
    let has_alpha = image.has_alpha();

    for row_y in y..y + height {
        for col_x in x..x + width {
            let pixel = image.pixel(col_x, row_y)?;
            for &channel in &parsed_map {
                let sample = read_channel(pixel, colorspace, has_alpha, channel);
                encode_sample(&mut out, sample, storage);
            }
        }
    }

    Ok(out)
}

/// 원시 바이트 버퍼를 지정한 채널 맵과 `StorageType`으로 해석해 이미지의 `(x, y, width, height)` 영역에 덮어씁니다.
#[allow(clippy::too_many_arguments)]
pub fn import_image_pixels(
    image: &mut Image,
    x: usize,
    y: usize,
    width: usize,
    height: usize,
    map: &str,
    storage: StorageType,
    data: &[u8],
) -> Result<()> {
    validate_region(image, x, y, width, height)?;
    let parsed_map = parse_map(map)?;
    let sample_size = storage.byte_size();
    let expected = compute_buffer_bytes(width, height, parsed_map.len(), sample_size)?;
    if data.len() != expected {
        return Err(Error::InvalidArgument(format!(
            "import pixel buffer length mismatch: got {}, expected {expected}",
            data.len()
        )));
    }

    let colorspace = image.colorspace();
    let has_alpha = image.has_alpha();
    let mut offset = 0;

    for row_y in y..y + height {
        for col_x in x..x + width {
            let pixel = image.pixel_mut(col_x, row_y)?;
            for &channel in &parsed_map {
                let sample = decode_sample(&data[offset..offset + sample_size], storage);
                write_channel(pixel, colorspace, has_alpha, channel, sample);
                offset += sample_size;
            }
        }
    }

    Ok(())
}
