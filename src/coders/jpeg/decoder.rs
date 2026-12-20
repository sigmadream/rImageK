//! `zune-jpeg` 디코더를 감싸 원시 JPEG 바이트를 `Image` 픽셀 버퍼로 변환합니다.

use zune_jpeg::JpegDecoder;
use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::zune_core::bytestream::ZCursor;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;

use super::JpegReadOptions;
use super::marker::{JpegColorspace, JpegHeader};
use crate::colorspace::jpeg_ycbcr_to_rgb_fixed;
use crate::error::{Error, Result};
use crate::image::{Colorspace, Image};
use crate::quantum::{QUANTUM_RANGE, Quantum, scale_char_to_quantum};

/// ITU-R BT.709 RGB -> Grayscale 변환 휘도 계수입니다.
const REC709_LUMA_R: f32 = 0.212656;
const REC709_LUMA_G: f32 = 0.715158;
const REC709_LUMA_B: f32 = 0.072186;

pub(crate) struct RawImage {
    pub width: usize,
    pub height: usize,
    pub components: usize,
    pub data: Vec<u8>,
}

fn map_error(err: DecodeErrors) -> Error {
    match err {
        DecodeErrors::IllegalMagicBytes(_) => Error::UnsupportedFormat("not a JPEG image".into()),
        DecodeErrors::ZeroError => Error::InvalidDimensions {
            width: 0,
            height: 0,
        },
        DecodeErrors::Unsupported(kind) => Error::UnsupportedFormat(format!("{kind:?}")),
        other => Error::CorruptImage(format!("{other:?}")),
    }
}

pub(crate) fn output_colorspace(header: &JpegHeader, options: &JpegReadOptions) -> ColorSpace {
    match (header.colorspace, options.colorspace) {
        (JpegColorspace::Grayscale, _) => ColorSpace::Luma,
        (JpegColorspace::Cmyk, _) => ColorSpace::CMYK,
        (JpegColorspace::Ycck, _) => ColorSpace::YCCK,
        (JpegColorspace::YCbCr, Some(Colorspace::YCbCr)) => ColorSpace::YCbCr,
        _ => ColorSpace::RGB,
    }
}

pub(crate) fn decode(
    bytes: &[u8],
    header: &JpegHeader,
    options: &JpegReadOptions,
) -> Result<RawImage> {
    let zune_options = DecoderOptions::default()
        .set_max_width(options.limits.max_width)
        .set_max_height(options.limits.max_height)
        .jpeg_set_out_colorspace(output_colorspace(header, options));
    let mut decoder = JpegDecoder::new_with_options(ZCursor::new(bytes), zune_options);
    let data = decoder.decode().map_err(map_error)?;
    let components = decoder
        .output_colorspace()
        .map_or(header.components.len(), |cs| cs.num_components());
    let (width, height) = decoder
        .dimensions()
        .ok_or_else(|| Error::CorruptImage("decoder reported no image dimensions".into()))?;
    Ok(RawImage {
        width,
        height,
        components,
        data,
    })
}

pub(crate) fn to_luma(image: Image) -> Result<Image> {
    let (width, height) = (image.width(), image.height());
    let mut pixels = Vec::with_capacity(width * height);
    for pixel in image.pixels().chunks_exact(image.channels()) {
        pixels.push(REC709_LUMA_R * pixel[0] + REC709_LUMA_G * pixel[1] + REC709_LUMA_B * pixel[2]);
    }
    Image::from_pixels(width, height, Colorspace::Gray, false, pixels)
}

fn char_to_quantum(value: u8) -> Quantum {
    scale_char_to_quantum(value)
}

fn inverted(value: u8) -> Quantum {
    QUANTUM_RANGE - scale_char_to_quantum(value)
}

pub(crate) fn to_image(
    raw: RawImage,
    header: &JpegHeader,
    options: &JpegReadOptions,
) -> Result<Image> {
    let stride = raw.width * raw.components;
    let expected = stride
        .checked_mul(raw.height)
        .ok_or(Error::AllocationOverflow)?;
    if raw.data.len() < expected {
        return Err(Error::CorruptImage(format!(
            "decoder produced {} bytes, expected {expected}",
            raw.data.len()
        )));
    }
    let data = &raw.data[..expected];
    match raw.components {
        1 => {
            let pixels = data.iter().map(|&v| char_to_quantum(v)).collect();
            Image::from_pixels(raw.width, raw.height, Colorspace::Gray, false, pixels)
        }
        3 => {
            let raw_ycbcr = header.colorspace == JpegColorspace::YCbCr
                && options.colorspace == Some(Colorspace::YCbCr);
            let colorspace = if raw_ycbcr {
                Colorspace::YCbCr
            } else {
                Colorspace::SRgb
            };
            let pixels = data.iter().map(|&v| char_to_quantum(v)).collect();
            Image::from_pixels(raw.width, raw.height, colorspace, false, pixels)
        }
        4 => {
            let to_rgb = options.colorspace == Some(Colorspace::SRgb);
            let mut pixels = Vec::with_capacity(if to_rgb {
                raw.width * raw.height * 3
            } else {
                expected
            });
            for px in data.as_chunks::<4>().0 {
                let cmyk: [Quantum; 4] = match header.colorspace {
                    JpegColorspace::Ycck => {
                        let [c, m, y] = jpeg_ycbcr_to_rgb_fixed(px[0], px[1], px[2]);
                        [inverted(c), inverted(m), inverted(y), inverted(px[3])]
                    }
                    _ => [
                        inverted(px[0]),
                        inverted(px[1]),
                        inverted(px[2]),
                        inverted(px[3]),
                    ],
                };
                if to_rgb {
                    let scale = |q: Quantum| q as f64 / f64::from(QUANTUM_RANGE);
                    let (r, g, b) = crate::colorspace::cmyk_to_rgb(
                        scale(cmyk[0]),
                        scale(cmyk[1]),
                        scale(cmyk[2]),
                        scale(cmyk[3]),
                    );
                    pixels.extend_from_slice(&[
                        (r * f64::from(QUANTUM_RANGE)) as Quantum,
                        (g * f64::from(QUANTUM_RANGE)) as Quantum,
                        (b * f64::from(QUANTUM_RANGE)) as Quantum,
                    ]);
                } else {
                    pixels.extend_from_slice(&cmyk);
                }
            }
            let colorspace = if to_rgb {
                Colorspace::SRgb
            } else {
                Colorspace::Cmyk
            };
            Image::from_pixels(raw.width, raw.height, colorspace, false, pixels)
        }
        other => Err(Error::UnsupportedFormat(format!(
            "JPEG with {other} components is not supported"
        ))),
    }
}
