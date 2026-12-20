//! JPEG 이미지 읽기·쓰기·헤더 조회(`ping`), 양자화 테이블 파싱 및 서브샘플링 옵션 처리를 제공합니다.

/// `zune-jpeg` 기반 JPEG 디코더 어댑터입니다.
pub mod decoder;
/// `jpeg-encoder` 기반 JPEG 인코더 어댑터입니다.
pub mod encoder;
/// JPEG 마커(SOF, DQT, APP0~APP15, EXIF/XMP/ICC) 파싱 및 직렬화 모듈입니다.
pub mod marker;

use std::collections::BTreeMap;

use crate::error::{Error, Result};
use crate::exif;
use crate::image::{Colorspace, Image, Orientation, Resolution, ResolutionUnit};
use crate::resource::ResourceLimits;

pub use marker::{JfifInfo, JpegColorspace, JpegComponent, JpegHeader};

/// JPEG 인코딩 기본 품질(92)입니다.
pub const DEFAULT_QUALITY: u8 = 92;

/// JPEG DCT 변환 방식 옵션입니다(`jpeg:dct-method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DctMethod {
    Default,
    ISlow,
    IFast,
    Float,
}

impl DctMethod {
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "default" => Some(Self::Default),
            "islow" => Some(Self::ISlow),
            "ifast" => Some(Self::IFast),
            "float" => Some(Self::Float),
            _ => None,
        }
    }
}

fn parse_bool(key: &str, value: &str) -> Result<bool> {
    match value.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "on" | "1" => Ok(true),
        "false" | "no" | "off" | "0" => Ok(false),
        other => Err(Error::InvalidArgument(format!(
            "{key}: expected a boolean value, got '{other}'"
        ))),
    }
}

fn parse_read_colorspace(text: &str) -> Option<Colorspace> {
    match text.trim().to_ascii_lowercase().as_str() {
        "ycbcr" | "ycc" | "rec601ycbcr" | "rec709ycbcr" => Some(Colorspace::YCbCr),
        "srgb" | "rgb" => Some(Colorspace::SRgb),
        "gray" | "grayscale" | "greyscale" => Some(Colorspace::Gray),
        "cmyk" => Some(Colorspace::Cmyk),
        _ => None,
    }
}

fn parse_dimensions(text: &str) -> Option<(usize, usize)> {
    let (width, height) = text.trim().split_once(['x', 'X'])?;
    let width = width.trim().parse::<usize>().ok()?;
    let height = height.trim().parse::<usize>().ok()?;
    Some((width, height))
}

/// 사용자 지정 휘도(`luma`)·색차(`chroma`) 8x8 양자화 테이블 쌍입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegQuantizationTables {
    pub luma: [u16; 64],
    pub chroma: [u16; 64],
}

impl JpegQuantizationTables {
    pub fn parse(text: &str) -> Result<Self> {
        let values = text
            .split([',', ';', ' ', '\t', '\n', '\r'])
            .filter(|t| !t.is_empty())
            .map(|t| {
                let value = t.parse::<u16>().map_err(|_| {
                    Error::InvalidArgument(format!("invalid jpeg:q-table value '{t}'"))
                })?;
                if value == 0 {
                    return Err(Error::InvalidArgument(
                        "jpeg:q-table values must be between 1 and 255".into(),
                    ));
                }
                Ok(value.min(255))
            })
            .collect::<Result<Vec<_>>>()?;
        match values.len() {
            64 => {
                let luma: [u16; 64] = values.try_into().unwrap();
                Ok(Self { luma, chroma: luma })
            }
            128 => {
                let (luma, chroma) = values.split_at(64);
                Ok(Self {
                    luma: luma.try_into().unwrap(),
                    chroma: chroma.try_into().unwrap(),
                })
            }
            other => Err(Error::InvalidArgument(format!(
                "jpeg:q-table expects 64 or 128 values, got {other}"
            ))),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegReadOptions {
    pub colorspace: Option<Colorspace>,
    pub fancy_upsampling: bool,
    pub block_smoothing: bool,
    pub size: Option<(usize, usize)>,
    pub detect_uhdr: bool,
    pub limits: ResourceLimits,
}

impl Default for JpegReadOptions {
    fn default() -> Self {
        Self {
            colorspace: None,
            fancy_upsampling: true,
            block_smoothing: true,
            size: None,
            detect_uhdr: true,
            limits: ResourceLimits::default(),
        }
    }
}

impl JpegReadOptions {
    pub fn from_defines(
        defines: &BTreeMap<String, String>,
        limits: ResourceLimits,
    ) -> Result<Self> {
        let mut options = Self {
            limits,
            ..Self::default()
        };
        for (key, value) in defines {
            match key.to_ascii_lowercase().as_str() {
                "jpeg:colorspace" => {
                    options.colorspace = Some(parse_read_colorspace(value).ok_or_else(|| {
                        Error::InvalidArgument(format!("unsupported jpeg:colorspace '{value}'"))
                    })?);
                }
                "jpeg:fancy-upsampling" => options.fancy_upsampling = parse_bool(key, value)?,
                "jpeg:block-smoothing" => options.block_smoothing = parse_bool(key, value)?,
                "jpeg:size" => {
                    options.size = Some(parse_dimensions(value).ok_or_else(|| {
                        Error::InvalidArgument(format!("invalid jpeg:size '{value}'"))
                    })?);
                }
                "jpeg:detect-uhdr" => options.detect_uhdr = parse_bool(key, value)?,
                _ => {}
            }
        }
        options.validate()?;
        Ok(options)
    }

    pub fn validate(&self) -> Result<()> {
        if !self.fancy_upsampling {
            return Err(Error::UnsupportedOption(
                "jpeg:fancy-upsampling=false is not supported by the zune-jpeg backend".into(),
            ));
        }
        if !self.block_smoothing {
            return Err(Error::UnsupportedOption(
                "jpeg:block-smoothing=false is not supported by the zune-jpeg backend".into(),
            ));
        }
        if self.size.is_some() {
            return Err(Error::UnsupportedOption(
                "jpeg:size scaled decoding is not supported by the zune-jpeg 0.5 backend".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JpegWriteOptions {
    pub quality: Option<u8>,
    pub progressive: bool,
    pub optimize_coding: bool,
    pub sampling_factor: Option<String>,
    pub colorspace: Option<JpegColorspace>,
    pub restart_interval: u16,
    pub dct_method: Option<DctMethod>,
    pub extent: Option<String>,
    pub quantization_tables: Option<JpegQuantizationTables>,
    pub arithmetic_coding: bool,
    pub strip: bool,
    pub gainmap_quality: Option<u8>,
}

impl Default for JpegWriteOptions {
    fn default() -> Self {
        Self {
            quality: None,
            progressive: false,
            optimize_coding: true,
            sampling_factor: None,
            colorspace: None,
            restart_interval: 0,
            dct_method: None,
            extent: None,
            quantization_tables: None,
            arithmetic_coding: false,
            strip: false,
            gainmap_quality: None,
        }
    }
}

impl JpegWriteOptions {
    pub fn from_defines(
        defines: &BTreeMap<String, String>,
        quality: Option<u8>,
        progressive: bool,
        strip: bool,
    ) -> Result<Self> {
        let mut options = Self {
            quality,
            progressive,
            strip,
            ..Self::default()
        };
        for (key, value) in defines {
            match key.to_ascii_lowercase().as_str() {
                "jpeg:extent" => options.extent = Some(value.clone()),
                "jpeg:sampling-factor" => options.sampling_factor = Some(value.clone()),
                "jpeg:colorspace" => {
                    options.colorspace = Some(JpegColorspace::parse(value).ok_or_else(|| {
                        Error::InvalidArgument(format!("unsupported jpeg:colorspace '{value}'"))
                    })?);
                }
                "jpeg:restart-interval" => {
                    options.restart_interval = value.trim().parse::<u16>().map_err(|_| {
                        Error::InvalidArgument(format!("invalid jpeg:restart-interval '{value}'"))
                    })?;
                }
                "jpeg:dct-method" => {
                    options.dct_method = Some(DctMethod::parse(value).ok_or_else(|| {
                        Error::InvalidArgument(format!("invalid jpeg:dct-method '{value}'"))
                    })?);
                }
                "jpeg:optimize-coding" => options.optimize_coding = parse_bool(key, value)?,
                "jpeg:arithmetic-coding" => options.arithmetic_coding = parse_bool(key, value)?,
                "jpeg:q-table" => {
                    options.quantization_tables = Some(JpegQuantizationTables::parse(value)?)
                }
                "uhdr:gainmap-quality" => {
                    let q = value.trim().parse::<u16>().map_err(|_| {
                        Error::InvalidArgument(format!("invalid uhdr:gainmap-quality '{value}'"))
                    })?;
                    if !(1..=100).contains(&q) {
                        return Err(Error::InvalidArgument(format!(
                            "uhdr:gainmap-quality must be between 1 and 100, got {q}"
                        )));
                    }
                    options.gainmap_quality = Some(q as u8);
                }
                _ => {}
            }
        }
        options.validate()?;
        Ok(options)
    }

    pub fn validate(&self) -> Result<()> {
        if let Some(quality) = self.quality
            && !(1..=100).contains(&quality)
        {
            return Err(Error::InvalidArgument(format!(
                "JPEG quality must be between 1 and 100, got {quality}"
            )));
        }
        if let Some(gq) = self.gainmap_quality
            && !(1..=100).contains(&gq)
        {
            return Err(Error::InvalidArgument(format!(
                "uhdr:gainmap-quality must be between 1 and 100, got {gq}"
            )));
        }
        if matches!(self.dct_method, Some(DctMethod::IFast | DctMethod::Float)) {
            return Err(Error::UnsupportedOption(format!(
                "jpeg:dct-method={:?} is not supported by the jpeg-encoder backend (islow only)",
                self.dct_method
            )));
        }
        if self.arithmetic_coding {
            return Err(Error::UnsupportedOption(
                "jpeg:arithmetic-coding is not supported by the jpeg-encoder backend".into(),
            ));
        }
        if let Some(extent) = &self.extent {
            parse_extent(extent)?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct JpegInfo {
    pub width: usize,
    pub height: usize,
    pub precision: u8,
    pub progressive: bool,
    pub colorspace: JpegColorspace,
    pub components: Vec<JpegComponent>,
    pub sampling_factor: String,
    pub quality: Option<u8>,
    pub jfif: Option<JfifInfo>,
    pub resolution: Resolution,
    pub orientation: Orientation,
    pub profiles: BTreeMap<String, Vec<u8>>,
    pub properties: BTreeMap<String, String>,
}

impl JpegInfo {
    fn from_header(header: &JpegHeader, raw_ycbcr: bool) -> Self {
        let mut profiles: BTreeMap<String, Vec<u8>> = header
            .profiles
            .iter()
            .map(|(name, data)| (name.to_ascii_lowercase(), data.clone()))
            .collect();
        if let Some(resources) = profiles.get("8bim").cloned() {
            for (id, data) in marker::extract_8bim_resources(&resources) {
                let (name, payload): (&str, Vec<u8>) = match id {
                    0x0404 => ("iptc", data.to_vec()),
                    0x040F => ("icc", data.to_vec()),
                    0x0422 => ("exif", exif::ensure_exif_header(data)),
                    0x0424 => ("xmp", data.to_vec()),
                    _ => continue,
                };
                profiles.entry(name.to_string()).or_insert(payload);
            }
        }
        let orientation = profiles
            .get("exif")
            .and_then(|profile| exif::read_orientation(profile))
            .unwrap_or(Orientation::Undefined);
        let mut resolution = Resolution {
            x: 72.0,
            y: 72.0,
            unit: ResolutionUnit::Undefined,
        };
        if let Some(jfif) = header.jfif {
            resolution.unit = match jfif.units {
                1 => ResolutionUnit::PixelsPerInch,
                2 => ResolutionUnit::PixelsPerCentimeter,
                _ => ResolutionUnit::Undefined,
            };
            let aspect_ratio = matches!(
                (jfif.x_density, jfif.y_density),
                (1, 1) | (3, 2) | (4, 3) | (16, 9) | (16, 10)
            );
            if !aspect_ratio {
                if jfif.x_density != 0 {
                    resolution.x = f64::from(jfif.x_density);
                }
                if jfif.y_density != 0 {
                    resolution.y = f64::from(jfif.y_density);
                }
            }
        }
        let mut properties = BTreeMap::new();
        properties.insert(
            "jpeg:colorspace".to_string(),
            header.out_colorspace_value(raw_ycbcr).to_string(),
        );
        properties.insert("jpeg:sampling-factor".to_string(), header.sampling_factor());
        if let Some(comment) = &header.comment {
            properties.insert("comment".to_string(), comment.clone());
        }
        Self {
            width: header.width,
            height: header.height,
            precision: header.precision,
            progressive: header.progressive,
            colorspace: header.colorspace,
            components: header.components.clone(),
            sampling_factor: header.sampling_factor(),
            quality: header.estimated_quality(),
            jfif: header.jfif,
            resolution,
            orientation,
            profiles,
            properties,
        }
    }
}

pub fn ping_jpeg(bytes: &[u8]) -> Result<JpegInfo> {
    ping_jpeg_with_limits(bytes, &ResourceLimits::default())
}

pub fn ping_jpeg_with_limits(bytes: &[u8], limits: &ResourceLimits) -> Result<JpegInfo> {
    ping_jpeg_with_options(
        bytes,
        &JpegReadOptions {
            limits: *limits,
            ..JpegReadOptions::default()
        },
    )
}

pub fn ping_jpeg_with_options(bytes: &[u8], options: &JpegReadOptions) -> Result<JpegInfo> {
    let header = marker::parse_header(bytes)?;
    options
        .limits
        .check_memory(header.width, header.height, header.components.len())?;
    let raw_ycbcr =
        header.colorspace == JpegColorspace::YCbCr && options.colorspace == Some(Colorspace::YCbCr);
    Ok(JpegInfo::from_header(&header, raw_ycbcr))
}

pub fn read_jpeg(bytes: &[u8], options: &JpegReadOptions) -> Result<Image> {
    options.validate()?;
    let header = marker::parse_header(bytes)?;
    options
        .limits
        .check_memory(header.width, header.height, header.components.len())?;
    if header.arithmetic {
        return Err(Error::UnsupportedFormat(
            "arithmetic coded JPEG is not supported by the zune-jpeg backend".into(),
        ));
    }
    if header.lossless {
        return Err(Error::UnsupportedFormat(
            "lossless JPEG is not supported by the zune-jpeg backend".into(),
        ));
    }
    if header.precision != 8 {
        return Err(Error::UnsupportedFormat(format!(
            "{}-bit JPEG is not supported by the zune-jpeg backend",
            header.precision
        )));
    }
    let raw_ycbcr =
        header.colorspace == JpegColorspace::YCbCr && options.colorspace == Some(Colorspace::YCbCr);
    let info = JpegInfo::from_header(&header, raw_ycbcr);
    let raw = decoder::decode(bytes, &header, options)?;
    let mut image = decoder::to_image(raw, &header, options)?;
    if options.colorspace == Some(Colorspace::Gray) && image.colorspace() != Colorspace::Gray {
        image = decoder::to_luma(image)?;
    }
    for (name, data) in &info.profiles {
        image.set_profile(name.clone(), data.clone());
    }
    for (key, value) in &info.properties {
        image.set_property(key.clone(), value.clone());
    }
    if options.detect_uhdr && is_uhdr_jpeg(&info.profiles, bytes) {
        image.set_artifact("jpeg:hdrgm", "true");
    }
    image.set_resolution(info.resolution);
    image.set_orientation(info.orientation);
    image.set_quality(info.quality);
    Ok(image)
}

pub fn parse_extent(text: &str) -> Result<u64> {
    let text = text.trim();
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.'))
        .unwrap_or(text.len());
    let (number_text, suffix) = text.split_at(split);
    let number: f64 = number_text
        .parse()
        .map_err(|_| Error::InvalidArgument(format!("invalid jpeg:extent '{text}'")))?;
    let multiplier = match suffix.trim().to_ascii_uppercase().as_str() {
        "" | "B" => 1.0,
        "K" | "KB" => 1.0e3,
        "KI" | "KIB" => 1024.0,
        "M" | "MB" => 1.0e6,
        "MI" | "MIB" => 1_048_576.0,
        "G" | "GB" => 1.0e9,
        "GI" | "GIB" => 1_073_741_824.0,
        other => {
            return Err(Error::InvalidArgument(format!(
                "unsupported jpeg:extent suffix '{other}'"
            )));
        }
    };
    let bytes = number * multiplier;
    if !bytes.is_finite() || bytes < 0.0 {
        return Err(Error::InvalidArgument(format!(
            "invalid jpeg:extent '{text}'"
        )));
    }
    Ok(bytes.round() as u64)
}

fn parse_sampling(text: &str) -> Result<Vec<(u8, u8)>> {
    let text = text.trim();
    if text.contains(':') {
        let shorthand: [(&str, (u8, u8)); 6] = [
            ("4:4:4", (1, 1)),
            ("4:2:2", (2, 1)),
            ("4:2:0", (2, 2)),
            ("4:4:0", (1, 2)),
            ("4:1:1", (4, 1)),
            ("4:1:0", (4, 2)),
        ];
        let luma = shorthand
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(text))
            .map(|(_, factor)| *factor)
            .ok_or_else(|| {
                Error::InvalidArgument(format!("unsupported jpeg:sampling-factor '{text}'"))
            })?;
        return Ok(vec![luma, (1, 1), (1, 1)]);
    }
    let mut factors = Vec::new();
    for token in text.split([',', ' ', ';']) {
        if token.is_empty() {
            continue;
        }
        let (h, v) = token
            .trim()
            .split_once(['x', 'X'])
            .map_or(Some((token.trim(), token.trim())), Some)
            .and_then(|(h, v)| Some((h.trim().parse::<u8>().ok()?, v.trim().parse::<u8>().ok()?)))
            .ok_or_else(|| {
                Error::InvalidArgument(format!("invalid jpeg:sampling-factor '{text}'"))
            })?;
        if h == 0 || v == 0 {
            return Err(Error::InvalidArgument(format!(
                "invalid jpeg:sampling-factor '{text}'"
            )));
        }
        factors.push((h, v));
    }
    if factors.is_empty() {
        return Err(Error::InvalidArgument(
            "jpeg:sampling-factor must not be empty".into(),
        ));
    }
    Ok(factors)
}

fn is_gray(image: &Image) -> bool {
    if image.colorspace() == Colorspace::Gray {
        return true;
    }
    image
        .pixels()
        .chunks_exact(image.channels())
        .all(|px| px[0] == px[1] && px[1] == px[2])
}

fn select_format(image: &Image, options: &JpegWriteOptions) -> Result<encoder::PixelFormat> {
    use encoder::PixelFormat;
    let requested = options.colorspace;
    match image.colorspace() {
        Colorspace::Gray => {
            if requested.is_some_and(|cs| cs != JpegColorspace::Grayscale) {
                return Err(Error::InvalidArgument(
                    "jpeg:colorspace does not match the grayscale image".into(),
                ));
            }
            Ok(PixelFormat::Luma)
        }
        Colorspace::Cmyk => match requested {
            None | Some(JpegColorspace::Ycck) => Ok(PixelFormat::CmykAsYcck),
            Some(JpegColorspace::Cmyk) => Ok(PixelFormat::Cmyk),
            Some(other) => Err(Error::InvalidArgument(format!(
                "jpeg:colorspace={} cannot be used with a CMYK image",
                other.name()
            ))),
        },
        Colorspace::YCbCr => match requested {
            None | Some(JpegColorspace::YCbCr) => Ok(PixelFormat::Ycbcr),
            Some(JpegColorspace::Rgb) => Err(Error::UnsupportedOption(
                "jpeg:colorspace=RGB (3-component RGB without YCbCr transform) is not supported by the jpeg-encoder backend".into(),
            )),
            Some(other) => Err(Error::InvalidArgument(format!(
                "jpeg:colorspace={} cannot be used with a YCbCr image",
                other.name()
            ))),
        },
        _ => match requested {
            None => Ok(if is_gray(image) {
                PixelFormat::Luma
            } else {
                PixelFormat::Rgb
            }),
            Some(JpegColorspace::YCbCr) => Ok(PixelFormat::Rgb),
            Some(JpegColorspace::Grayscale) => {
                if is_gray(image) {
                    Ok(PixelFormat::Luma)
                } else {
                    Err(Error::InvalidArgument(
                        "jpeg:colorspace=GRAYSCALE requires a grayscale image".into(),
                    ))
                }
            }
            Some(JpegColorspace::Rgb) => Err(Error::UnsupportedOption(
                "jpeg:colorspace=RGB (3-component RGB without YCbCr transform) is not supported by the jpeg-encoder backend".into(),
            )),
            Some(other) => Err(Error::InvalidArgument(format!(
                "jpeg:colorspace={} cannot be used with an RGB image",
                other.name()
            ))),
        },
    }
}

fn resolve_sampling(
    image: &Image,
    options: &JpegWriteOptions,
    format: encoder::PixelFormat,
    quality: u8,
) -> Result<Option<(u8, u8)>> {
    let requested = match &options.sampling_factor {
        Some(text) => Some(text.clone()),
        None => {
            let declared = options.colorspace.map(|cs| cs.jcs_value()).or_else(|| {
                image
                    .property("jpeg:colorspace")
                    .and_then(|value| value.trim().parse::<u8>().ok())
            });
            if declared == Some(format.jcs_input_value()) {
                image.property("jpeg:sampling-factor").map(str::to_string)
            } else {
                None
            }
        }
    };
    let Some(text) = requested else {
        return Ok(if quality < 90 && format == encoder::PixelFormat::Rgb {
            Some((2, 2))
        } else {
            None
        });
    };
    let factors = parse_sampling(&text)?;
    let expected = format.components();
    if factors.len() > expected {
        return Err(Error::InvalidArgument(format!(
            "jpeg:sampling-factor '{text}' has {} entries but the JPEG has {expected} components",
            factors.len()
        )));
    }
    let luma = factors[0];
    let chroma_uniform = factors[1..].iter().all(|&(h, v)| (h, v) == (1, 1));
    let supported = match format {
        encoder::PixelFormat::Luma => factors.iter().all(|&(h, v)| (h, v) == (1, 1)),
        encoder::PixelFormat::Rgb | encoder::PixelFormat::Ycbcr => {
            chroma_uniform && matches!(luma, (1, 1) | (1, 2) | (2, 1) | (2, 2) | (4, 1) | (4, 2))
        }
        encoder::PixelFormat::Cmyk | encoder::PixelFormat::CmykAsYcck => {
            chroma_uniform && luma == (1, 1)
        }
    };
    if !supported {
        return Err(Error::UnsupportedOption(format!(
            "jpeg:sampling-factor '{text}' is not supported by the jpeg-encoder backend for this color format"
        )));
    }
    Ok(Some(luma))
}

fn density_for(image: &Image) -> (u16, u16, u8) {
    let resolution = image.resolution();
    if resolution.x > 0.0 && resolution.x < 32767.0 && resolution.y > 0.0 && resolution.y < 32767.0
    {
        let (x, y) = (resolution.x as u16, resolution.y as u16);
        if x > 0 && y > 0 {
            let units = match resolution.unit {
                ResolutionUnit::PixelsPerInch => 1,
                ResolutionUnit::PixelsPerCentimeter => 2,
                ResolutionUnit::Undefined => 0,
            };
            return (x, y, units);
        }
    }
    (1, 1, 0)
}

fn build_app_segments(image: &Image, options: &JpegWriteOptions) -> Vec<(u8, Vec<u8>)> {
    if options.strip {
        return Vec::new();
    }
    let mut segments = Vec::new();
    if let Some(exif) = image.profile("exif") {
        let mut data = exif.to_vec();
        exif::sync_exif_profile(
            &mut data,
            image.width(),
            image.height(),
            image.resolution(),
            image.orientation(),
        );
        segments.push((1, marker::exif_payload(&data)));
    }
    if let Some(xmp) = image.profile("xmp")
        && xmp.len() + 29 <= 65533
    {
        segments.push((1, marker::xmp_payload(xmp)));
    }
    if let Some(icc) = image.profile("icc") {
        for payload in marker::icc_payloads(icc) {
            segments.push((2, payload));
        }
    }
    let photoshop = image
        .profile("8bim")
        .map(|data| ("8bim", data))
        .or_else(|| image.profile("iptc").map(|data| ("iptc", data)));
    if let Some((name, data)) = photoshop {
        for chunk in data.chunks(65500) {
            segments.push((13, marker::photoshop_payload(name, chunk)));
        }
    }
    for (name, data) in image.profiles() {
        if let Some(number) = name
            .strip_prefix("app")
            .and_then(|rest| rest.parse::<u8>().ok())
            && (1..=15).contains(&number)
            && !matches!(number, 2 | 13)
        {
            for chunk in data.chunks(65533) {
                segments.push((number, chunk.to_vec()));
            }
        }
    }
    segments
}

fn encode_with_quality(image: &Image, options: &JpegWriteOptions, quality: u8) -> Result<Vec<u8>> {
    let format = select_format(image, options)?;
    let luma_sampling = resolve_sampling(image, options, format, quality)?;
    let quant_tables = options.quantization_tables.as_ref().map(|tables| {
        (
            encoder::scale_custom_table(&tables.luma, quality),
            encoder::scale_custom_table(&tables.chroma, quality),
        )
    });
    let app_segments = build_app_segments(image, options);
    let mut jpeg = encoder::encode(encoder::Request {
        image,
        quality,
        progressive: options.progressive,
        optimize: options.optimize_coding,
        luma_sampling,
        restart_interval: options.restart_interval,
        format,
        quant_tables,
        density: density_for(image),
        app_segments: &app_segments,
    })?;
    if !options.strip
        && let Some(comment) = image.property("comment")
    {
        jpeg = marker::insert_com_markers(&jpeg, comment);
    }
    Ok(jpeg)
}

fn search_extent_quality(
    image: &Image,
    options: &JpegWriteOptions,
    extent: u64,
    maximum_quality: u8,
) -> Result<u8> {
    let mut minimum: u16 = 2;
    let mut maximum: u16 = if maximum_quality < 2 {
        101
    } else {
        u16::from(maximum_quality)
    };
    while minimum < maximum {
        let quality = (minimum + (maximum - minimum).div_ceil(2)) as u8;
        let encoded = encode_with_quality(image, options, quality)?;
        if encoded.len() as u64 <= extent {
            minimum = u16::from(quality) + 1;
        } else {
            maximum = u16::from(quality) - 1;
        }
    }
    Ok((minimum - 1).max(2) as u8)
}

pub fn write_jpeg(image: &Image, options: &JpegWriteOptions) -> Result<Vec<u8>> {
    options.validate()?;
    let maximum_quality = options
        .quality
        .or(image.quality())
        .unwrap_or(DEFAULT_QUALITY);
    let quality = match &options.extent {
        Some(extent) => {
            search_extent_quality(image, options, parse_extent(extent)?, maximum_quality)?
        }
        None => maximum_quality,
    };
    encode_with_quality(image, options, quality)
}

const GAIN_MAP_NS: &[u8] = b"http://ns.adobe.com/hdr-gain-map/1.0/";
const ISO_GAIN_MAP_NS: &[u8] = b"urn:iso:std:iso:ts:21496:-1";

fn contains_bytes(haystack: &[u8], needle: &[u8]) -> bool {
    haystack.windows(needle.len()).any(|w| w == needle)
}

pub fn is_uhdr_xmp(xmp: &[u8]) -> bool {
    const HDRGM_PREFIX: &[u8] = b"hdrgm:";
    contains_bytes(xmp, GAIN_MAP_NS)
        || contains_bytes(xmp, ISO_GAIN_MAP_NS)
        || contains_bytes(xmp, HDRGM_PREFIX)
}

pub fn is_uhdr_jpeg(profiles: &BTreeMap<String, Vec<u8>>, bytes: &[u8]) -> bool {
    if profiles.get("xmp").is_some_and(|xmp| is_uhdr_xmp(xmp)) {
        return true;
    }
    if profiles.contains_key("mpf") {
        return contains_bytes(bytes, GAIN_MAP_NS) || contains_bytes(bytes, ISO_GAIN_MAP_NS);
    }
    false
}

pub fn parse_hdrgm_scalar(text: &str) -> Result<f64> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(Error::InvalidArgument("empty hdrgm scalar value".into()));
    }
    let val = trimmed
        .parse::<f64>()
        .map_err(|_| Error::InvalidArgument(format!("invalid hdrgm scalar '{trimmed}'")))?;
    if !val.is_finite() {
        return Err(Error::InvalidArgument(format!(
            "non-finite hdrgm scalar '{trimmed}'"
        )));
    }
    Ok(val)
}

pub fn parse_hdrgm_vector(text: &str) -> Result<[f64; 3]> {
    let parts: Vec<&str> = text.split(',').collect();
    if parts.len() != 3 {
        return Err(Error::InvalidArgument(format!(
            "hdrgm vector expects 3 comma-separated floats, got '{}'",
            text.trim()
        )));
    }
    Ok([
        parse_hdrgm_scalar(parts[0])?,
        parse_hdrgm_scalar(parts[1])?,
        parse_hdrgm_scalar(parts[2])?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn extent_parser_handles_si_and_binary_suffixes() {
        assert_eq!(parse_extent("1024").unwrap(), 1024);
        assert_eq!(parse_extent("50KB").unwrap(), 50_000);
        assert_eq!(parse_extent("50KiB").unwrap(), 51_200);
        assert_eq!(parse_extent("1.5MB").unwrap(), 1_500_000);
        assert_eq!(parse_extent("2G").unwrap(), 2_000_000_000);
        assert!(parse_extent("50XB").is_err());
        assert!(parse_extent("abc").is_err());
    }

    #[test]
    fn sampling_factor_parser_supports_shorthand_and_explicit_forms() {
        assert_eq!(
            parse_sampling("4:4:4").unwrap(),
            vec![(1, 1), (1, 1), (1, 1)]
        );
        assert_eq!(
            parse_sampling("4:2:2").unwrap(),
            vec![(2, 1), (1, 1), (1, 1)]
        );
        assert_eq!(
            parse_sampling("4:2:0").unwrap(),
            vec![(2, 2), (1, 1), (1, 1)]
        );
        assert_eq!(
            parse_sampling("2x2,1x1,1x1").unwrap(),
            vec![(2, 2), (1, 1), (1, 1)]
        );
        assert_eq!(parse_sampling("1x1,1x1,1x1,1x1").unwrap().len(), 4);
        assert!(parse_sampling("4:2:1").is_err());
        assert!(parse_sampling("0x1").is_err());
        assert!(parse_sampling("").is_err());
    }

    #[test]
    fn write_options_reject_unsupported_backend_features() {
        let defines = BTreeMap::from([
            ("jpeg:dct-method".to_string(), "float".to_string()),
            ("jpeg:arithmetic-coding".to_string(), "true".to_string()),
        ]);
        assert!(matches!(
            JpegWriteOptions::from_defines(&defines, None, false, false),
            Err(Error::UnsupportedOption(_))
        ));

        let mut options = JpegWriteOptions {
            dct_method: Some(DctMethod::Float),
            ..JpegWriteOptions::default()
        };
        assert!(matches!(
            options.validate(),
            Err(Error::UnsupportedOption(_))
        ));
        options.dct_method = Some(DctMethod::ISlow);
        assert!(options.validate().is_ok());

        let read_defines = BTreeMap::from([("jpeg:size".to_string(), "35x23".to_string())]);
        assert!(matches!(
            JpegReadOptions::from_defines(&read_defines, ResourceLimits::default()),
            Err(Error::UnsupportedOption(_))
        ));

        let invalid = BTreeMap::from([("jpeg:q-table".to_string(), "1 2 3".to_string())]);
        assert!(JpegWriteOptions::from_defines(&invalid, None, false, false).is_err());
        assert!(matches!(
            JpegWriteOptions::from_defines(&BTreeMap::new(), Some(0), false, false),
            Err(Error::InvalidArgument(_))
        ));
    }

    #[test]
    fn quantization_table_scaling_matches_libjpeg() {
        const LUMA: [u16; 64] = [
            16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57,
            69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55,
            64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100,
            103, 99,
        ];
        assert_eq!(encoder::scale_custom_table(&LUMA, 50), LUMA);
        assert_eq!(encoder::scale_custom_table(&LUMA, 100), [1; 64]);
        let scaled = encoder::scale_custom_table(&LUMA, 25);
        assert_eq!(scaled[0], 32);
        assert_eq!(scaled[63], 198);
    }
}
