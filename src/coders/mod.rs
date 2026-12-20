//! JPEG, PNM, Ultra HDR(UHDR) 포맷의 통합 읽기·쓰기·메타데이터 조회(`ping`) 진입점을 제공합니다.

/// JPEG 인코더, 디코더 및 마커 파서 모듈입니다.
pub mod jpeg;
/// Netpbm(PBM/PGM/PPM) ASCII·바이너리 코덱 모듈입니다.
pub mod pnm;
/// Ultra HDR(베이스 JPEG + 게인맵 JPEG + HDRGM XMP) 코덱 모듈입니다.
pub mod uhdr;

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::blob::{Blob, ImageFormat};
use crate::error::{Error, Result};
use crate::image::{Colorspace, Image, Orientation, Resolution};
use crate::resource::ResourceLimits;

/// 픽셀 전체를 디코딩하지 않고 헤더만 읽어 추출한 이미지 요약 정보입니다.
#[derive(Debug, Clone, PartialEq)]
pub struct PingInfo {
    pub format: ImageFormat,
    pub width: usize,
    pub height: usize,
    pub colorspace: Colorspace,
    pub sampling_factor: Option<String>,
    pub quality: Option<u8>,
    pub progressive: bool,
    pub resolution: Resolution,
    pub orientation: Orientation,
    pub profiles: BTreeMap<String, Vec<u8>>,
    pub properties: BTreeMap<String, String>,
}

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

/// 이미지 읽기 시 전달하는 포맷별 `defines` 옵션과 리소스 제한 설정입니다.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ReadOptions {
    pub defines: BTreeMap<String, String>,
    pub limits: ResourceLimits,
}

/// 이미지 저장 시 품질, 프로그레시브 여부, 메타데이터 제거(`strip`) 등을 지정하는 옵션입니다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WriteOptions {
    pub defines: BTreeMap<String, String>,
    pub quality: Option<u8>,
    pub progressive: bool,
    pub strip: bool,
    pub pnm_maxval: u16,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            defines: BTreeMap::new(),
            quality: None,
            progressive: false,
            strip: false,
            pnm_maxval: 255,
        }
    }
}

pub fn resolve_format(name: &str) -> Option<(ImageFormat, bool)> {
    match name.trim().to_ascii_uppercase().as_str() {
        "JPEG" | "JPG" | "JPE" => Some((ImageFormat::Jpeg, false)),
        "PJPEG" => Some((ImageFormat::Jpeg, true)),
        "PBM" => Some((ImageFormat::Pbm, false)),
        "PGM" => Some((ImageFormat::Pgm, false)),
        "PPM" | "PNM" => Some((ImageFormat::Ppm, false)),
        "PAM" => Some((ImageFormat::Pam, false)),
        _ => None,
    }
}

/// `Blob`의 매직 바이트를 감지해 적절한 코덱으로 이미지를 디코딩합니다.
pub fn read_image_from_blob(blob: &Blob) -> Result<Image> {
    read_image_from_blob_with_options(blob, &ReadOptions::default())
}

pub fn read_image_from_blob_with_options(blob: &Blob, options: &ReadOptions) -> Result<Image> {
    match blob.detect_format() {
        ImageFormat::Pbm | ImageFormat::Pgm | ImageFormat::Ppm => pnm::read_pnm(blob.as_bytes()),
        ImageFormat::Jpeg => {
            let jpeg_opts = jpeg::JpegReadOptions::from_defines(&options.defines, options.limits)?;
            jpeg::read_jpeg(blob.as_bytes(), &jpeg_opts)
        }
        other => Err(Error::UnsupportedFormat(format!("{other:?}"))),
    }
}

/// 파일 경로에서 이미지를 읽어 디코딩합니다.
pub fn read_image_from_file(path: impl AsRef<Path>) -> Result<Image> {
    read_image_from_file_with_options(path, &ReadOptions::default())
}

pub fn read_image_from_file_with_options(
    path: impl AsRef<Path>,
    options: &ReadOptions,
) -> Result<Image> {
    let blob = Blob::from_file(path)?;
    read_image_from_blob_with_options(&blob, options)
}

pub fn ping_image_from_blob(blob: &Blob) -> Result<PingInfo> {
    ping_image_from_blob_with_options(blob, &ReadOptions::default())
}

pub fn ping_image_from_blob_with_options(blob: &Blob, options: &ReadOptions) -> Result<PingInfo> {
    match blob.detect_format() {
        ImageFormat::Jpeg => {
            let jpeg_opts = jpeg::JpegReadOptions::from_defines(&options.defines, options.limits)?;
            let info = jpeg::ping_jpeg_with_options(blob.as_bytes(), &jpeg_opts)?;
            let colorspace = match info.colorspace {
                jpeg::JpegColorspace::Grayscale => Colorspace::Gray,
                jpeg::JpegColorspace::Cmyk | jpeg::JpegColorspace::Ycck => Colorspace::Cmyk,
                jpeg::JpegColorspace::YCbCr => {
                    if jpeg_opts.colorspace == Some(Colorspace::YCbCr) {
                        Colorspace::YCbCr
                    } else {
                        Colorspace::SRgb
                    }
                }
                jpeg::JpegColorspace::Rgb => Colorspace::SRgb,
            };
            Ok(PingInfo {
                format: ImageFormat::Jpeg,
                width: info.width,
                height: info.height,
                colorspace,
                sampling_factor: Some(info.sampling_factor),
                quality: info.quality,
                progressive: info.progressive,
                resolution: info.resolution,
                orientation: info.orientation,
                profiles: info.profiles,
                properties: info.properties,
            })
        }
        fmt @ (ImageFormat::Pbm | ImageFormat::Pgm | ImageFormat::Ppm) => {
            let img = pnm::read_pnm(blob.as_bytes())?;
            Ok(PingInfo {
                format: fmt,
                width: img.width(),
                height: img.height(),
                colorspace: img.colorspace(),
                sampling_factor: None,
                quality: img.quality(),
                progressive: false,
                resolution: img.resolution(),
                orientation: img.orientation(),
                profiles: img.profiles().clone(),
                properties: img.properties().clone(),
            })
        }
        other => Err(Error::UnsupportedFormat(format!("{other:?}"))),
    }
}

pub fn ping_image_from_file(path: impl AsRef<Path>) -> Result<PingInfo> {
    ping_image_from_file_with_options(path, &ReadOptions::default())
}

pub fn ping_image_from_file_with_options(
    path: impl AsRef<Path>,
    options: &ReadOptions,
) -> Result<PingInfo> {
    let blob = Blob::from_file(path)?;
    ping_image_from_blob_with_options(&blob, options)
}

pub fn write_image_to_bytes(
    image: &Image,
    format: &str,
    options: &WriteOptions,
) -> Result<Vec<u8>> {
    let (fmt, force_progressive) =
        resolve_format(format).ok_or_else(|| Error::UnsupportedFormat(format.to_string()))?;
    match fmt {
        ImageFormat::Jpeg => {
            let jpeg_opts = jpeg::JpegWriteOptions::from_defines(
                &options.defines,
                options.quality,
                options.progressive || force_progressive,
                options.strip,
            )?;
            jpeg::write_jpeg(image, &jpeg_opts)
        }
        ImageFormat::Pbm | ImageFormat::Pgm | ImageFormat::Ppm => {
            pnm::write_pnm(image, options.pnm_maxval)
        }
        other => Err(Error::UnsupportedFormat(format!("{other:?}"))),
    }
}

pub fn write_image_to_blob(image: &Image, format: &str, options: &WriteOptions) -> Result<Blob> {
    Ok(Blob::new(write_image_to_bytes(image, format, options)?))
}

pub fn write_image_to_writer<W: Write>(
    image: &Image,
    format: &str,
    options: &WriteOptions,
    mut writer: W,
) -> Result<()> {
    let bytes = write_image_to_bytes(image, format, options)?;
    writer.write_all(&bytes)?;
    writer.flush()?;
    Ok(())
}

pub fn write_image_to_stdout(image: &Image, format: &str, options: &WriteOptions) -> Result<()> {
    write_image_to_writer(image, format, options, io::stdout().lock())
}

pub fn write_image_to_file_by_name(
    image: &Image,
    spec: &str,
    options: &WriteOptions,
) -> Result<()> {
    if let Some((prefix, target)) = spec.split_once(':') {
        if target == "-" {
            return write_image_to_stdout(image, prefix, options);
        }
        if !prefix.is_empty() && resolve_format(prefix).is_some() {
            let bytes = write_image_to_bytes(image, prefix, options)?;
            return atomic_write(Path::new(target), &bytes);
        }
    }
    let path = Path::new(spec);
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .ok_or_else(|| Error::UnsupportedFormat(format!("cannot infer format from '{spec}'")))?;
    let bytes = write_image_to_bytes(image, ext, options)?;
    atomic_write(path, &bytes)
}

pub fn write_image_to_file(
    image: &Image,
    path: impl AsRef<Path>,
    format: Option<&str>,
    options: &WriteOptions,
) -> Result<()> {
    let path = path.as_ref();
    let fmt = match format {
        Some(f) => f,
        None => path
            .extension()
            .and_then(|e| e.to_str())
            .ok_or_else(|| Error::UnsupportedFormat("missing file extension".into()))?,
    };
    let bytes = write_image_to_bytes(image, fmt, options)?;
    atomic_write(path, &bytes)
}

pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("output");
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path: PathBuf = parent.join(format!(".{file_name}.{}.{seq}.tmp", std::process::id()));

    let write_res = (|| -> io::Result<()> {
        let mut file = fs::File::create(&tmp_path)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(err) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }

    if let Err(err) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(())
}
