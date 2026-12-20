//! RGB, JPEG YCbCr(BT.601 풀 레인지), CMYK 간 색공간 변환 함수를 제공합니다.

use rayon::prelude::*;

use crate::simd::{
    rgb_to_ycbcr_slice_scalar, rgb_to_ycbcr_slice_simd, ycbcr_to_rgb_slice_scalar,
    ycbcr_to_rgb_slice_simd,
};

/// BT.601 Cb/Cr 정규화 역수 계수입니다.
const CBCR_B_SCALE: f64 = 1.0 / 1.772;
const CRCR_R_SCALE: f64 = 1.0 / 1.402;
/// `rayon` 병렬 청크 분할을 시작하는 최소 슬라이스 길이(1,024픽셀 = 3,072개 채널 값)입니다.
const YCBCR_PAR_CHUNK: usize = 3 * 1024;

/// 정규화된 RGB(`0.0..=1.0`)를 JPEG YCbCr(`0.0..=1.0`)로 변환합니다.
pub fn rgb_to_ycbcr(red: f64, green: f64, blue: f64) -> (f64, f64, f64) {
    let y = 0.299 * red + 0.587 * green + 0.114 * blue;
    let cb = 0.5 + (blue - y) * CBCR_B_SCALE;
    let cr = 0.5 + (red - y) * CRCR_R_SCALE;
    (y, cb, cr)
}

/// JPEG YCbCr(`0.0..=1.0`)를 정규화된 RGB(`0.0..=1.0`)로 변환합니다.
pub fn ycbcr_to_rgb(y: f64, cb: f64, cr: f64) -> (f64, f64, f64) {
    let red = y + 1.402 * (cr - 0.5);
    let blue = y + 1.772 * (cb - 0.5);
    let green = (y - 0.299 * red - 0.114 * blue) / 0.587;
    (red, green, blue)
}

/// 인터리브된 RGB 슬라이스를 단일 스레드 스칼라 경로로 YCbCr로 변환합니다.
pub fn rgb_slice_to_ycbcr_single(src: &[f64], dst: &mut [f64]) {
    rgb_to_ycbcr_slice_scalar(src, dst);
}

/// 인터리브된 RGB 슬라이스를 SIMD 및 멀티스레딩(`rayon`)으로 YCbCr로 변환합니다.
pub fn rgb_slice_to_ycbcr(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "RGB buffer length must be a multiple of 3"
    );
    if src.len() >= YCBCR_PAR_CHUNK {
        src.par_chunks(YCBCR_PAR_CHUNK)
            .zip(dst.par_chunks_mut(YCBCR_PAR_CHUNK))
            .for_each(|(src_chunk, dst_chunk)| rgb_to_ycbcr_slice_simd(src_chunk, dst_chunk));
    } else {
        rgb_to_ycbcr_slice_simd(src, dst);
    }
}

/// 인터리브된 YCbCr 슬라이스를 단일 스레드 스칼라 경로로 RGB로 변환합니다.
pub fn ycbcr_slice_to_rgb_single(src: &[f64], dst: &mut [f64]) {
    ycbcr_to_rgb_slice_scalar(src, dst);
}

/// 인터리브된 YCbCr 슬라이스를 SIMD 및 멀티스레딩(`rayon`)으로 RGB로 변환합니다.
pub fn ycbcr_slice_to_rgb(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "YCbCr buffer length must be a multiple of 3"
    );
    if src.len() >= YCBCR_PAR_CHUNK {
        src.par_chunks(YCBCR_PAR_CHUNK)
            .zip(dst.par_chunks_mut(YCBCR_PAR_CHUNK))
            .for_each(|(src_chunk, dst_chunk)| ycbcr_to_rgb_slice_simd(src_chunk, dst_chunk));
    } else {
        ycbcr_to_rgb_slice_simd(src, dst);
    }
}

/// 정규화된 CMYK(`0.0..=1.0`)를 RGB(`0.0..=1.0`)로 변환합니다.
pub fn cmyk_to_rgb(cyan: f64, magenta: f64, yellow: f64, black: f64) -> (f64, f64, f64) {
    (
        (1.0 - cyan) * (1.0 - black),
        (1.0 - magenta) * (1.0 - black),
        (1.0 - yellow) * (1.0 - black),
    )
}

// 14비트 고정소수점(Q14) JPEG YCbCr -> RGB 변환 계수입니다.
const Y_CF: i32 = 16384; // 1.0 * 2^14
const CR_CF: i32 = 22970; // 1.402 * 2^14
const CB_CF: i32 = 29032; // 1.772 * 2^14
const C_G_CR_COEF_1: i32 = -11700; // -0.71414 * 2^14
const C_G_CB_COEF_2: i32 = -5638; // -0.34414 * 2^14
const YUV_PREC: i32 = 14;
const YUV_RND: i32 = (1 << (YUV_PREC - 1)) - 1;

fn clamp_u8(value: i32) -> u8 {
    value.clamp(0, 255) as u8
}

/// 8비트 JPEG YCbCr 픽셀을 14비트 고정소수점 정수 연산으로 빠르게 RGB로 변환합니다.
pub fn jpeg_ycbcr_to_rgb_fixed(y: u8, cb: u8, cr: u8) -> [u8; 3] {
    let cr_centered = i32::from(cr) - 128;
    let cb_centered = i32::from(cb) - 128;
    let y_scaled = i32::from(y) * Y_CF + YUV_RND;
    [
        clamp_u8((y_scaled + cr_centered * CR_CF) >> YUV_PREC),
        clamp_u8(
            (y_scaled + cr_centered * C_G_CR_COEF_1 + cb_centered * C_G_CB_COEF_2) >> YUV_PREC,
        ),
        clamp_u8((y_scaled + cb_centered * CB_CF) >> YUV_PREC),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close_tol(actual: f64, expected: f64, tol: f64) -> bool {
        (actual - expected).abs() < tol
    }

    fn close(actual: f64, expected: f64) -> bool {
        close_tol(actual, expected, 1.0e-6)
    }

    #[test]
    fn validate_rgb_to_jpeg_ycbcr_reference_vector() {
        let (y, cb, cr) = rgb_to_ycbcr(0.545877, 0.966567, 0.463759);
        assert!(close(y, 0.783460), "y={y}");
        assert!(close(cb, 0.319581), "cb={cb}");
        assert!(close(cr, 0.330539), "cr={cr}");
    }

    #[test]
    fn validate_jpeg_ycbcr_to_rgb_reference_vector() {
        let (r, g, b) = ycbcr_to_rgb(0.783460, 0.319581, 0.330539);
        assert!(close_tol(r, 0.545877, 1.0e-5), "r={r}");
        assert!(close_tol(g, 0.966567, 1.0e-5), "g={g}");
        assert!(close_tol(b, 0.463759, 1.0e-5), "b={b}");
    }

    #[test]
    fn rgb_ycbcr_roundtrip_and_extremes() {
        for (r, g, b) in [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.1, 0.9, 0.4)] {
            let (y, cb, cr) = rgb_to_ycbcr(r, g, b);
            let (r2, g2, b2) = ycbcr_to_rgb(y, cb, cr);
            assert!(close(r2, r) && close(g2, g) && close(b2, b));
        }
        let (y, cb, cr) = rgb_to_ycbcr(1.0, 1.0, 1.0);
        assert!(close(y, 1.0) && close(cb, 0.5) && close(cr, 0.5));
    }

    #[test]
    fn cmyk_inversion_matches_imagemagick_convention() {
        let (r, g, b) = cmyk_to_rgb(0.75, 0.5, 0.25, 0.0);
        assert_eq!((r, g, b), (0.25, 0.5, 0.75));
        let (r, _, _) = cmyk_to_rgb(0.0, 0.0, 0.0, 0.5);
        assert_eq!(r, 0.5);
    }

    #[test]
    fn fixed_point_ycbcr_matches_float_formula_within_one_level() {
        for y in [0u8, 16, 77, 128, 200, 255] {
            for cb in [0u8, 64, 128, 200, 255] {
                for cr in [0u8, 64, 128, 200, 255] {
                    let fixed = jpeg_ycbcr_to_rgb_fixed(y, cb, cr);
                    let (r, g, b) = ycbcr_to_rgb(
                        f64::from(y) / 255.0,
                        f64::from(cb) / 255.0,
                        f64::from(cr) / 255.0,
                    );
                    for (actual, expected) in [
                        (f64::from(fixed[0]), r),
                        (f64::from(fixed[1]), g),
                        (f64::from(fixed[2]), b),
                    ] {
                        let clamped = expected.clamp(0.0, 1.0) * 255.0;
                        assert!(
                            (actual - clamped.round()).abs() <= 1.0,
                            "y={y} cb={cb} cr={cr}: {actual} vs {clamped}"
                        );
                    }
                }
            }
        }
    }
}
