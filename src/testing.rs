//! 테스트용 합성 이미지 생성, 픽셀 단위 오차 비교(`ComparisonReport`),
//! 원본 ImageMagick(`magick`) 실행 파일 호출을 지원하는 테스트 유틸리티 모듈입니다.

use std::env;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use crate::coders::pnm::read_pnm;
use crate::error::{Error, Result};
use crate::image::{Colorspace, Image};
use crate::quantum::{QUANTUM_RANGE, QUANTUM_RANGE_F64, Quantum};

/// 허용 오차를 처음 초과한 픽셀 좌표, 채널 인덱스 및 절대 오차 정보입니다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mismatch {
    pub x: usize,
    pub y: usize,
    pub channel: usize,
    pub diff: f64,
}

/// 두 이미지를 비교한 결과(최초 불일치 위치, 최대 절대 오차, RMSE)를 담습니다.
#[derive(Debug, Clone, PartialEq)]
pub struct ComparisonReport {
    pub first_mismatch: Option<Mismatch>,
    pub max_abs_diff: f64,
    pub rmse: f64,
}

/// 테스트 픽스처(`rose.pnm` 등)가 위치한 디렉터리 경로를 반환합니다.
pub fn imagemagick_tests_dir() -> PathBuf {
    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let local_tests = manifest_dir.join("tests");
    if local_tests.join("rose.pnm").exists() {
        return local_tests;
    }
    manifest_dir.join("ImageMagick").join("tests")
}

pub fn load_rose_bytes() -> Vec<u8> {
    fs::read(imagemagick_tests_dir().join("rose.pnm")).expect("failed to read tests/rose.pnm")
}

pub fn load_rose() -> Image {
    read_pnm(&load_rose_bytes()).expect("failed to decode tests/rose.pnm")
}

/// `MAGICK_BIN` 환경 변수 또는 시스템 `PATH`에서 원본 `magick` 실행 파일을 탐색합니다.
pub fn find_magick_binary() -> Option<PathBuf> {
    if let Ok(explicit) = env::var("MAGICK_BIN") {
        let path = PathBuf::from(explicit);
        if path.is_file() {
            return Some(path);
        }
    }
    let exe_name = if cfg!(windows) {
        "magick.exe"
    } else {
        "magick"
    };
    if let Ok(path_var) = env::var("PATH") {
        for dir in env::split_paths(&path_var) {
            let candidate = dir.join(exe_name);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}

pub fn run_oracle_magick_raw(args: &[&str], input_bytes: &[u8]) -> Result<Vec<u8>> {
    run_oracle_magick_bytes(args, input_bytes, "pnm:-")
}

pub fn run_oracle_magick_bytes(
    args: &[&str],
    input_bytes: &[u8],
    output_spec: &str,
) -> Result<Vec<u8>> {
    let bin = find_magick_binary()
        .ok_or_else(|| Error::OracleUnavailable("`magick` binary not found in PATH".into()))?;
    let mut cmd = Command::new(bin);
    cmd.arg("-");
    for arg in args {
        cmd.arg(arg);
    }
    cmd.arg(output_spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    let mut child = cmd.spawn()?;
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(input_bytes)?;
    }
    let output = child.wait_with_output()?;
    if !output.status.success() {
        return Err(Error::OracleFailed {
            status: output.status.code(),
            stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
        });
    }
    Ok(output.stdout)
}

/// 원본 `magick` 실행 파일에 인자와 입력 바이트를 전달하고 출력 이미지를 `Image`로 디코딩해 반환합니다.
pub fn run_oracle_magick(args: &[&str], input_bytes: &[u8]) -> Result<Image> {
    let pnm = run_oracle_magick_raw(args, input_bytes)?;
    read_pnm(&pnm)
}

fn check_image_shapes(actual: &Image, expected: &Image) -> Result<()> {
    if actual.width() != expected.width() || actual.height() != expected.height() {
        return Err(Error::ComparisonFailed(format!(
            "dimension mismatch: actual {}x{} vs expected {}x{}",
            actual.width(),
            actual.height(),
            expected.width(),
            expected.height()
        )));
    }
    if actual.channels() != expected.channels() {
        return Err(Error::ComparisonFailed(format!(
            "channel count mismatch: actual {} vs expected {}",
            actual.channels(),
            expected.channels()
        )));
    }
    Ok(())
}

fn compare_with_limits(
    actual: &Image,
    expected: &Image,
    channel_limits: &[f64],
) -> Result<ComparisonReport> {
    check_image_shapes(actual, expected)?;

    let mut first_mismatch = None;
    let mut worst_diff = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let total_samples = actual.width() * actual.height() * actual.channels();

    for y in 0..actual.height() {
        for x in 0..actual.width() {
            let ap = actual.pixel(x, y)?;
            let ep = expected.pixel(x, y)?;
            for c in 0..actual.channels() {
                let diff = (f64::from(ap[c]) - f64::from(ep[c])).abs();
                if diff > worst_diff {
                    worst_diff = diff;
                }
                if diff > channel_limits[c] && first_mismatch.is_none() {
                    first_mismatch = Some(Mismatch {
                        x,
                        y,
                        channel: c,
                        diff,
                    });
                }
                let norm = diff / QUANTUM_RANGE_F64;
                sum_sq += norm * norm;
            }
        }
    }

    let rmse = if total_samples == 0 {
        0.0
    } else {
        (sum_sq / total_samples as f64).sqrt()
    };

    Ok(ComparisonReport {
        first_mismatch,
        max_abs_diff: worst_diff,
        rmse,
    })
}

pub fn compare_images(
    actual: &Image,
    expected: &Image,
    max_abs_diff: f64,
) -> Result<ComparisonReport> {
    let limits = vec![max_abs_diff; actual.channels()];
    compare_with_limits(actual, expected, &limits)
}

pub fn assert_images_exact(actual: &Image, expected: &Image) {
    let report = compare_images(actual, expected, 0.0).expect("image comparison failed");
    if let Some(m) = report.first_mismatch {
        panic!(
            "images differ at ({}, {}) channel {}: diff={} (actual={:?}, expected={:?})",
            m.x,
            m.y,
            m.channel,
            m.diff,
            actual.pixel(m.x, m.y),
            expected.pixel(m.x, m.y)
        );
    }
}

pub fn assert_images_near(actual: &Image, expected: &Image, max_abs_diff: f64, max_rmse: f64) {
    let report = compare_images(actual, expected, max_abs_diff).expect("image comparison failed");
    if let Some(m) = report.first_mismatch {
        panic!(
            "images exceed max_abs_diff={max_abs_diff} at ({}, {}) channel {}: diff={} (rmse={})",
            m.x, m.y, m.channel, m.diff, report.rmse
        );
    }
    if report.rmse > max_rmse {
        panic!(
            "normalized RMSE {} exceeds limit {max_rmse} (max_abs_diff={})",
            report.rmse, report.max_abs_diff
        );
    }
}

pub fn assert_images_per_channel(
    actual: &Image,
    expected: &Image,
    max_abs_per_channel: &[f64],
    max_rmse: Option<f64>,
) {
    assert_eq!(
        actual.channels(),
        max_abs_per_channel.len(),
        "per-channel tolerance length mismatch"
    );
    let report = compare_with_limits(actual, expected, max_abs_per_channel)
        .expect("image comparison failed");
    if let Some(m) = report.first_mismatch {
        panic!(
            "channel {} at ({}, {}) diff {} > {}",
            m.channel, m.x, m.y, m.diff, max_abs_per_channel[m.channel]
        );
    }
    if let Some(limit) = max_rmse {
        assert!(
            report.rmse <= limit,
            "normalized RMSE {} > {limit}",
            report.rmse
        );
    }
}

pub fn make_solid(
    width: usize,
    height: usize,
    colorspace: Colorspace,
    has_alpha: bool,
    color: &[Quantum],
) -> Result<Image> {
    let mut img = Image::new(width, height, colorspace, has_alpha)?;
    for y in 0..height {
        for x in 0..width {
            img.set_pixel(x, y, color)?;
        }
    }
    Ok(img)
}

pub fn make_checker(
    width: usize,
    height: usize,
    colorspace: Colorspace,
    has_alpha: bool,
    a: &[Quantum],
    b: &[Quantum],
) -> Result<Image> {
    let mut img = Image::new(width, height, colorspace, has_alpha)?;
    for y in 0..height {
        for x in 0..width {
            let color = if (x + y) % 2 == 0 { a } else { b };
            img.set_pixel(x, y, color)?;
        }
    }
    Ok(img)
}

pub fn make_coord_grid(width: usize, height: usize) -> Result<Image> {
    let mut img = Image::new(width, height, Colorspace::SRgb, false)?;
    let max_x = width.saturating_sub(1).max(1) as f32;
    let max_y = height.saturating_sub(1).max(1) as f32;
    for y in 0..height {
        for x in 0..width {
            let r = (x as f32 / max_x) * QUANTUM_RANGE;
            let g = (y as f32 / max_y) * QUANTUM_RANGE;
            let b = (((x + y) % 256) as f32 / 255.0) * QUANTUM_RANGE;
            img.set_pixel(x, y, &[r, g, b])?;
        }
    }
    Ok(img)
}

pub fn make_gradient_x(width: usize, height: usize) -> Result<Image> {
    let mut img = Image::new(width, height, Colorspace::SRgb, false)?;
    let denom = width.saturating_sub(1).max(1) as f32;
    for y in 0..height {
        for x in 0..width {
            let v = (x as f32 / denom) * QUANTUM_RANGE;
            img.set_pixel(x, y, &[v, v, v])?;
        }
    }
    Ok(img)
}

pub fn make_alpha_edge(width: usize, height: usize) -> Result<Image> {
    let mut img = Image::new(width, height, Colorspace::SRgb, true)?;
    let mid = width / 2;
    for y in 0..height {
        for x in 0..width {
            if x < mid {
                img.set_pixel(x, y, &[QUANTUM_RANGE, 0.0, 0.0, QUANTUM_RANGE])?;
            } else {
                img.set_pixel(x, y, &[0.0, 0.0, 0.0, 0.0])?;
            }
        }
    }
    Ok(img)
}

pub fn make_resize_filter_pattern(
    width: usize,
    height: usize,
    colorspace: Colorspace,
    has_alpha: bool,
) -> Result<Image> {
    let mut img = Image::new(width, height, colorspace, has_alpha)?;
    let channels = img.channels();
    let mut px = vec![0.0_f32; channels];
    for y in 0..height {
        for x in 0..width {
            for (c, slot) in px.iter_mut().enumerate() {
                *slot = ((x * 1103 + y * 917 + c * 257) % 65536) as f32;
            }
            img.set_pixel(x, y, &px)?;
        }
    }
    Ok(img)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeCaseSpec {
    pub name: &'static str,
    pub src_width: usize,
    pub src_height: usize,
    pub dst_width: usize,
    pub dst_height: usize,
    pub colorspace: Colorspace,
    pub has_alpha: bool,
    pub has_write_mask: bool,
    pub protected_channels: &'static [usize],
}

pub fn all_resize_case_specs() -> Vec<ResizeCaseSpec> {
    vec![
        ResizeCaseSpec {
            name: "rgb-down-64x48",
            src_width: 64,
            src_height: 48,
            dst_width: 16,
            dst_height: 12,
            colorspace: Colorspace::SRgb,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgb-up-20x15",
            src_width: 20,
            src_height: 15,
            dst_width: 50,
            dst_height: 38,
            colorspace: Colorspace::SRgb,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgb-remainder-20x15",
            src_width: 20,
            src_height: 15,
            dst_width: 8,
            dst_height: 4,
            colorspace: Colorspace::SRgb,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgba-18x14",
            src_width: 18,
            src_height: 14,
            dst_width: 9,
            dst_height: 7,
            colorspace: Colorspace::SRgb,
            has_alpha: true,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgba-copy-alpha",
            src_width: 18,
            src_height: 14,
            dst_width: 9,
            dst_height: 7,
            colorspace: Colorspace::SRgb,
            has_alpha: true,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgba-blend-alpha",
            src_width: 18,
            src_height: 14,
            dst_width: 9,
            dst_height: 7,
            colorspace: Colorspace::SRgb,
            has_alpha: true,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "gray-17x13",
            src_width: 17,
            src_height: 13,
            dst_width: 8,
            dst_height: 6,
            colorspace: Colorspace::Gray,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "gray-40x30",
            src_width: 40,
            src_height: 30,
            dst_width: 20,
            dst_height: 15,
            colorspace: Colorspace::Gray,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "rgb-red-only",
            src_width: 40,
            src_height: 30,
            dst_width: 20,
            dst_height: 15,
            colorspace: Colorspace::SRgb,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[1, 2],
        },
        ResizeCaseSpec {
            name: "cmyk-40x30",
            src_width: 40,
            src_height: 30,
            dst_width: 20,
            dst_height: 15,
            colorspace: Colorspace::Cmyk,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[],
        },
        ResizeCaseSpec {
            name: "cmyk-cyan-only",
            src_width: 40,
            src_height: 30,
            dst_width: 20,
            dst_height: 15,
            colorspace: Colorspace::Cmyk,
            has_alpha: false,
            has_write_mask: false,
            protected_channels: &[1, 2, 3],
        },
        ResizeCaseSpec {
            name: "rgb-write-mask",
            src_width: 20,
            src_height: 16,
            dst_width: 10,
            dst_height: 8,
            colorspace: Colorspace::SRgb,
            has_alpha: false,
            has_write_mask: true,
            protected_channels: &[],
        },
    ]
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResizeReferenceCase {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub channels: usize,
    pub samples: Vec<u16>,
}

impl ResizeReferenceCase {
    pub fn sample(&self, x: usize, y: usize, channel: usize) -> u16 {
        self.samples[(y * self.width + x) * self.channels + channel]
    }

    pub fn to_image(&self, colorspace: Colorspace, has_alpha: bool) -> Result<Image> {
        let mut img = Image::new(self.width, self.height, colorspace, has_alpha)?;
        let mut px = vec![0.0_f32; img.channels()];
        for y in 0..self.height {
            for x in 0..self.width {
                for (c, slot) in px.iter_mut().enumerate() {
                    *slot = f32::from(self.sample(x, y, c));
                }
                img.set_pixel(x, y, &px)?;
            }
        }
        Ok(img)
    }
}

pub fn parse_resize_reference_file(path: impl AsRef<Path>) -> Result<Vec<ResizeReferenceCase>> {
    let text = fs::read_to_string(path)?;
    let mut cases = Vec::new();
    let mut current: Option<ResizeReferenceCase> = None;

    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("CASE ") {
            if let Some(prev) = current.take() {
                cases.push(prev);
            }
            let mut parts = rest.split_whitespace();
            let name = parts
                .next()
                .ok_or_else(|| Error::CorruptImage("missing CASE name".into()))?
                .to_string();
            let width: usize = parts
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Error::CorruptImage("invalid CASE width".into()))?;
            let height: usize = parts
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Error::CorruptImage("invalid CASE height".into()))?;
            let channels: usize = parts
                .next()
                .and_then(|s| s.parse().ok())
                .ok_or_else(|| Error::CorruptImage("invalid CASE channels".into()))?;
            current = Some(ResizeReferenceCase {
                name,
                width,
                height,
                channels,
                samples: Vec::with_capacity(width * height * channels),
            });
        } else if let Some(ref mut case) = current {
            for tok in trimmed.split_whitespace() {
                let val: u16 = tok
                    .parse()
                    .map_err(|_| Error::CorruptImage(format!("invalid sample {tok}")))?;
                case.samples.push(val);
            }
        }
    }
    if let Some(last) = current.take() {
        cases.push(last);
    }
    Ok(cases)
}

pub fn compare_resize_reference_case(
    reference: &ResizeReferenceCase,
    actual: &Image,
) -> Result<u16> {
    let spec = all_resize_case_specs()
        .into_iter()
        .find(|s| s.name == reference.name);
    let protected = spec.map(|s| s.protected_channels).unwrap_or(&[]);
    let has_write_mask = spec.is_some_and(|s| s.has_write_mask);

    if actual.width() != reference.width || actual.height() != reference.height {
        return Err(Error::ComparisonFailed(format!(
            "case {} dimension mismatch: {}x{} vs {}x{}",
            reference.name,
            actual.width(),
            actual.height(),
            reference.width,
            reference.height
        )));
    }
    let expected_img_channels = if has_write_mask {
        reference.channels.saturating_sub(1)
    } else {
        reference.channels
    };
    if actual.channels() != expected_img_channels {
        return Err(Error::ComparisonFailed(format!(
            "case {} channel mismatch: actual {} vs expected {}",
            reference.name,
            actual.channels(),
            expected_img_channels
        )));
    }
    let write_mask = if has_write_mask {
        Some(actual.write_mask().ok_or_else(|| {
            Error::ComparisonFailed(format!("case {} missing write mask", reference.name))
        })?)
    } else {
        None
    };

    let mut max_diff: u16 = 0;
    for y in 0..reference.height {
        for x in 0..reference.width {
            let px = actual.pixel(x, y)?;
            for (c, &val) in px.iter().enumerate() {
                let actual_q = val.round().clamp(0.0, QUANTUM_RANGE) as u16;
                let ref_q = reference.sample(x, y, c);
                let diff = actual_q.abs_diff(ref_q);
                if protected.contains(&c) && diff != 0 {
                    return Err(Error::ComparisonFailed(format!(
                        "case {} protected channel {c} at ({x}, {y}) diff={diff}",
                        reference.name
                    )));
                }
                if diff > 1 {
                    return Err(Error::ComparisonFailed(format!(
                        "case {} channel {c} at ({x}, {y}) diff={diff} > 1",
                        reference.name
                    )));
                }
                if diff > max_diff {
                    max_diff = diff;
                }
            }
            if let Some(mask) = write_mask {
                let actual_mask_q = mask[y * reference.width + x]
                    .round()
                    .clamp(0.0, QUANTUM_RANGE) as u16;
                let ref_mask_q = reference.sample(x, y, actual.channels());
                let diff = actual_mask_q.abs_diff(ref_mask_q);
                if diff != 0 {
                    return Err(Error::ComparisonFailed(format!(
                        "case {} write mask at ({x}, {y}) diff={diff}",
                        reference.name
                    )));
                }
            }
        }
    }
    Ok(max_diff)
}

pub fn run_resize_reference_suite<F>(cases: &[ResizeReferenceCase], mut f: F) -> Result<u16>
where
    F: FnMut(&ResizeCaseSpec, &Image) -> Result<Image>,
{
    let specs = all_resize_case_specs();
    let mut overall_max = 0_u16;
    for spec in &specs {
        let reference = cases
            .iter()
            .find(|c| c.name == spec.name)
            .ok_or_else(|| Error::InvalidArgument(format!("missing case {}", spec.name)))?;
        let input = make_resize_filter_pattern(
            spec.src_width,
            spec.src_height,
            spec.colorspace,
            spec.has_alpha,
        )?;
        let actual = f(spec, &input)?;
        let diff = compare_resize_reference_case(reference, &actual)?;
        if diff > overall_max {
            overall_max = diff;
        }
    }
    Ok(overall_max)
}
