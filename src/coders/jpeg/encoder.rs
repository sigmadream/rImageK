//! `jpeg-encoder` 크레이트를 감싸 `Image`를 JPEG 비트스트림으로 인코딩합니다.

use jpeg_encoder::{
    ChromaSubsamplingMethod, ColorType, Encoder, PixelDensity, PixelDensityUnit,
    QuantizationTableType, SamplingFactor,
};

use crate::error::{Error, Result};
use crate::image::Image;
use crate::quantum::scale_quantum_to_char;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PixelFormat {
    Luma,
    Rgb,
    Ycbcr,
    Cmyk,
    CmykAsYcck,
}

impl PixelFormat {
    pub(crate) const fn components(self) -> usize {
        match self {
            Self::Luma => 1,
            Self::Rgb | Self::Ycbcr => 3,
            Self::Cmyk | Self::CmykAsYcck => 4,
        }
    }

    const fn invert_mask(self) -> [bool; 4] {
        match self {
            Self::Cmyk => [true, true, true, true],
            Self::CmykAsYcck => [true, true, true, false],
            _ => [false, false, false, false],
        }
    }

    const fn color_type(self) -> ColorType {
        match self {
            Self::Luma => ColorType::Luma,
            Self::Rgb => ColorType::Rgb,
            Self::Ycbcr => ColorType::Ycbcr,
            Self::Cmyk => ColorType::Cmyk,
            Self::CmykAsYcck => ColorType::CmykAsYcck,
        }
    }

    pub(crate) const fn jcs_input_value(self) -> u8 {
        match self {
            Self::Luma => 1,
            Self::Rgb => 2,
            Self::Ycbcr => 3,
            Self::Cmyk | Self::CmykAsYcck => 4,
        }
    }
}

pub(crate) struct Request<'a> {
    pub image: &'a Image,
    pub quality: u8,
    pub progressive: bool,
    pub optimize: bool,
    pub luma_sampling: Option<(u8, u8)>,
    pub restart_interval: u16,
    pub format: PixelFormat,
    pub quant_tables: Option<([u16; 64], [u16; 64])>,
    pub density: (u16, u16, u8),
    pub app_segments: &'a [(u8, Vec<u8>)],
}

fn collect_samples(image: &Image, channels: usize, invert: [bool; 4]) -> Vec<u8> {
    let src_channels = image.channels();
    let mut out = Vec::with_capacity(image.width() * image.height() * channels);
    for pixel in image.pixels().chunks_exact(src_channels) {
        for (idx, &q) in pixel[..channels].iter().enumerate() {
            let value = scale_quantum_to_char(q);
            out.push(if invert[idx] { 255 - value } else { value });
        }
    }
    out
}

/// libjpeg 표준 스케일링 공식에 따라 품질(1~100)을 반영한 사용자 지정 양자화 테이블을 계산합니다.
pub(crate) fn scale_custom_table(table: &[u16; 64], quality: u8) -> [u16; 64] {
    let quality = quality.clamp(1, 100) as u32;
    let scale = if quality < 50 {
        5000 / quality
    } else {
        200 - quality * 2
    };
    let mut out = [1u16; 64];
    for (i, &value) in table.iter().enumerate() {
        out[i] = (((u32::from(value) * scale + 50) / 100).clamp(1, 255)) as u16;
    }
    out
}

pub(crate) fn encode(request: Request<'_>) -> Result<Vec<u8>> {
    let width = u16::try_from(request.image.width())
        .map_err(|_| Error::InvalidArgument("JPEG width must not exceed 65535 pixels".into()))?;
    let height = u16::try_from(request.image.height())
        .map_err(|_| Error::InvalidArgument("JPEG height must not exceed 65535 pixels".into()))?;
    let samples = collect_samples(
        request.image,
        request.format.components(),
        request.format.invert_mask(),
    );

    let mut output = Vec::new();
    let mut encoder = Encoder::new(&mut output, request.quality);
    encoder.set_chroma_subsampling_method(ChromaSubsamplingMethod::Average);
    encoder.set_progressive(request.progressive);
    // jpeg-encoder 0.7.1 optimized Huffman tables with chroma subsampling trigger
    // decode mismatches in zune-jpeg 0.5.15, and optimized Huffman tables with
    // restart intervals do not reset prev_dc during frequency counting.
    let use_optimized = request.optimize
        && request.restart_interval == 0
        && request.luma_sampling.is_none_or(|s| s == (1, 1));
    encoder.set_optimized_huffman_tables(use_optimized);
    encoder.set_restart_interval(request.restart_interval);
    let sampling = match request.luma_sampling {
        Some((h, v)) => SamplingFactor::from_factors(h, v).ok_or_else(|| {
            Error::UnsupportedOption(format!(
                "chroma sampling factor {h}x{v} is not supported by the jpeg-encoder backend"
            ))
        })?,
        None => SamplingFactor::F_1_1,
    };
    encoder.set_sampling_factor(sampling);
    if let Some((luma, chroma)) = request.quant_tables {
        encoder.set_quantization_tables(
            QuantizationTableType::Custom(Box::new(luma)),
            QuantizationTableType::Custom(Box::new(chroma)),
        );
    }
    let (x_density, y_density, units) = request.density;
    encoder.set_density(PixelDensity {
        density: (x_density, y_density),
        unit: match units {
            1 => PixelDensityUnit::Inches,
            2 => PixelDensityUnit::Centimeters,
            _ => PixelDensityUnit::PixelAspectRatio,
        },
    });
    for (number, data) in request.app_segments {
        encoder
            .add_app_segment(*number, data.clone())
            .map_err(|err| Error::InvalidArgument(format!("JPEG APP segment rejected: {err}")))?;
    }
    encoder
        .encode(&samples, width, height, request.format.color_type())
        .map_err(|err| Error::InvalidArgument(format!("JPEG encoding failed: {err}")))?;
    Ok(output)
}
