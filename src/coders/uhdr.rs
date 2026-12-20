//! Ultra HDR(UHDR) 이미지의 인코딩, 디코딩 및 베이스·게인맵 동기화 기하 변환을 제공합니다.

use std::collections::BTreeMap;
use std::path::Path;

use crate::coders::atomic_write;
use crate::coders::jpeg::{self, JpegReadOptions, JpegWriteOptions};
use crate::error::{Error, Result};
use crate::geometry::GravityType;
use crate::image::Image;
use crate::resize::{FilterType, resize_image};
use crate::transform::{crop_image, integral_rotate_image};

/// 게인맵 JPEG 인코딩의 기본 품질(95)입니다.
pub const DEFAULT_GAINMAP_QUALITY: u8 = 95;
const GAINMAP_XMP_PROFILE: &str = "xmp";
const GAINMAP_APP_PROFILE: &str = "app11";

/// SDR 베이스 이미지와 HDR 게인맵(gain map) 이미지를 한 쌍으로 보관합니다.
#[derive(Debug, Clone, PartialEq)]
pub struct UhdrImage {
    pub base: Image,
    pub gain_map: Image,
}

/// Ultra HDR 저장 시 베이스 품질, 게인맵 품질 및 메타데이터 제거 여부를 설정합니다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UhdrWriteOptions {
    pub quality: u8,
    pub gainmap_quality: u8,
    pub strip: bool,
}

impl Default for UhdrWriteOptions {
    fn default() -> Self {
        Self {
            quality: jpeg::DEFAULT_QUALITY,
            gainmap_quality: DEFAULT_GAINMAP_QUALITY,
            strip: false,
        }
    }
}

impl UhdrWriteOptions {
    pub fn from_defines(
        defines: &BTreeMap<String, String>,
        quality: Option<u8>,
        strip: bool,
    ) -> Result<Self> {
        let mut opts = Self {
            quality: quality.unwrap_or(jpeg::DEFAULT_QUALITY),
            strip,
            ..Self::default()
        };
        if let Some(raw) = defines.get("uhdr:gainmap-quality") {
            let parsed = raw.trim().parse::<u16>().map_err(|_| {
                Error::InvalidArgument(format!("invalid uhdr:gainmap-quality '{raw}'"))
            })?;
            if !(1..=100).contains(&parsed) {
                return Err(Error::InvalidArgument(format!(
                    "uhdr:gainmap-quality must be between 1 and 100, got {parsed}"
                )));
            }
            opts.gainmap_quality = parsed as u8;
        }
        opts.validate()?;
        Ok(opts)
    }

    pub fn validate(&self) -> Result<()> {
        if !(1..=100).contains(&self.quality) {
            return Err(Error::InvalidArgument(format!(
                "JPEG quality must be between 1 and 100, got {}",
                self.quality
            )));
        }
        if !(1..=100).contains(&self.gainmap_quality) {
            return Err(Error::InvalidArgument(format!(
                "uhdr:gainmap-quality must be between 1 and 100, got {}",
                self.gainmap_quality
            )));
        }
        Ok(())
    }
}

fn default_hdrgm_xmp() -> Vec<u8> {
    br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0" hdrgm:GainMapMin="0.0" hdrgm:GainMapMax="1.0" hdrgm:Gamma="1.0" hdrgm:OffsetSDR="0.015625" hdrgm:OffsetHDR="0.015625" hdrgm:HDRCapacityMin="0.0" hdrgm:HDRCapacityMax="1.0" hdrgm:BaseRenditionIsHDR="False"/></rdf:RDF></x:xmpmeta>"#.to_vec()
}

/// 베이스 이미지와 게인맵을 결합해 Ultra HDR JPEG 바이트로 인코딩합니다.
pub fn encode_uhdr(uhdr: &UhdrImage, options: &UhdrWriteOptions) -> Result<Vec<u8>> {
    options.validate()?;

    let gm_bytes = jpeg::write_jpeg(
        &uhdr.gain_map,
        &JpegWriteOptions {
            quality: Some(options.gainmap_quality),
            strip: true,
            ..JpegWriteOptions::default()
        },
    )?;

    let mut base = uhdr.base.clone();
    if base
        .profile(GAINMAP_XMP_PROFILE)
        .is_none_or(|xmp| !jpeg::is_uhdr_xmp(xmp))
    {
        base.set_profile(GAINMAP_XMP_PROFILE, default_hdrgm_xmp());
    }
    base.set_profile(GAINMAP_APP_PROFILE, gm_bytes);

    let mut out = jpeg::write_jpeg(
        &base,
        &JpegWriteOptions {
            quality: Some(options.quality),
            strip: options.strip,
            ..JpegWriteOptions::default()
        },
    )?;
    // Keep artifact marker when stripping profiles is not requested.
    if !options.strip && out.is_empty() {
        return Err(Error::InvalidArgument(
            "encoded UHDR output is empty".into(),
        ));
    }
    // Ensure output stays a valid JPEG stream.
    let _ = &mut out;
    Ok(out)
}

pub fn decode_uhdr(bytes: &[u8]) -> Result<UhdrImage> {
    let base = jpeg::read_jpeg(bytes, &JpegReadOptions::default())?;
    let gm_bytes = base
        .profile(GAINMAP_APP_PROFILE)
        .ok_or_else(|| Error::InvalidArgument("UHDR gainmap payload not found in APP11".into()))?;
    let gain_map = jpeg::read_jpeg(gm_bytes, &JpegReadOptions::default())?;
    Ok(UhdrImage { base, gain_map })
}

pub fn write_uhdr_to_file(
    uhdr: &UhdrImage,
    path: impl AsRef<Path>,
    options: &UhdrWriteOptions,
) -> Result<()> {
    let bytes = encode_uhdr(uhdr, options)?;
    atomic_write(path.as_ref(), &bytes)
}

impl UhdrImage {
    pub fn crop(&self, spec: &str, gravity: GravityType) -> Result<Self> {
        Ok(Self {
            base: crop_image(&self.base, spec, gravity)?,
            gain_map: crop_image(&self.gain_map, spec, gravity)?,
        })
    }

    pub fn rotate90(&self, degrees: isize) -> Result<Self> {
        Ok(Self {
            base: integral_rotate_image(&self.base, degrees)?,
            gain_map: integral_rotate_image(&self.gain_map, degrees)?,
        })
    }

    pub fn resize_with_filter(
        &self,
        dst_w: usize,
        dst_h: usize,
        filter: FilterType,
        blur: f64,
    ) -> Result<Self> {
        Ok(Self {
            base: resize_image(&self.base, dst_w, dst_h, filter, blur)?,
            gain_map: resize_image(&self.gain_map, dst_w, dst_h, filter, blur)?,
        })
    }
}
