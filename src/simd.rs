//! x86_64 AVX2/SSE2 SIMD 가속 연산과 아키텍처 독립 스칼라(scalar) 폴백 구현을 제공합니다.
//!
//! 실행 시점에 CPU 명령어 지원 여부(`is_x86_feature_detected!`)를 확인해
//! 최적 경로를 자동 선택하며, 모든 SIMD 경로는 스칼라 구현과 비트 단위 일치를 보장합니다.

use crate::quantum::{QUANTUM_RANGE, Quantum, scale_char_to_quantum, scale_quantum_to_char};

const CBCR_B_SCALE: f64 = 1.0 / 1.772;
const CRCR_R_SCALE: f64 = 1.0 / 1.402;

/// 8비트 슬라이스를 `Quantum` 슬라이스로 변환하는 스칼라 폴백 구현입니다.
#[inline]
pub fn scale_chars_to_quanta_scalar(src: &[u8], dst: &mut [Quantum]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = scale_char_to_quantum(s);
    }
}

/// `Quantum` 슬라이스를 8비트 슬라이스로 변환하는 스칼라 폴백 구현입니다.
#[inline]
pub fn scale_quanta_to_chars_scalar(src: &[Quantum], dst: &mut [u8]) {
    debug_assert_eq!(src.len(), dst.len());
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = scale_quantum_to_char(s);
    }
}

/// 8비트 슬라이스를 `Quantum` 슬라이스로 변환합니다(AVX2 -> SSE2 -> 스칼라 자동 선택).
pub fn scale_chars_to_quanta(src: &[u8], dst: &mut [Quantum]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support is checked at runtime and slice lengths match.
            unsafe {
                scale_chars_to_quanta_avx2(src, dst);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support is checked at runtime and slice lengths match.
            unsafe {
                scale_chars_to_quanta_sse2(src, dst);
            }
            return;
        }
    }
    scale_chars_to_quanta_scalar(src, dst);
}

/// `Quantum` 슬라이스를 8비트 슬라이스로 변환합니다(AVX2 -> SSE2 -> 스칼라 자동 선택).
pub fn scale_quanta_to_chars(src: &[Quantum], dst: &mut [u8]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support is checked at runtime and slice lengths match.
            unsafe {
                scale_quanta_to_chars_avx2(src, dst);
            }
            return;
        }
        if std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support is checked at runtime and slice lengths match.
            unsafe {
                scale_quanta_to_chars_sse2(src, dst);
            }
            return;
        }
    }
    scale_quanta_to_chars_scalar(src, dst);
}

/// 1D 필터 컨볼루션 누적(`acc[i] += weight * src[i]`)의 스칼라 구현입니다.
#[inline]
pub fn convolve_accumulate_scalar(acc: &mut [f64], src: &[Quantum], weight: f64) {
    debug_assert_eq!(acc.len(), src.len());
    for (a, &s) in acc.iter_mut().zip(src.iter()) {
        *a += weight * f64::from(s);
    }
}

/// 1D 필터 컨볼루션 누적(`acc[i] += weight * src[i]`)을 SIMD(AVX2/SSE2) 또는 스칼라로 수행합니다.
#[inline]
pub fn convolve_accumulate(acc: &mut [f64], src: &[Quantum], weight: f64) {
    debug_assert_eq!(acc.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    {
        if acc.len() >= 4 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support is checked at runtime and slice lengths match.
            unsafe {
                convolve_accumulate_avx2(acc, src, weight);
            }
            return;
        }
        if acc.len() >= 2 && std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support is checked at runtime and slice lengths match.
            unsafe {
                convolve_accumulate_sse2(acc, src, weight);
            }
            return;
        }
    }
    convolve_accumulate_scalar(acc, src, weight);
}

/// 인터리브 RGB 슬라이스를 YCbCr로 변환하는 스칼라 구현입니다.
#[inline]
pub fn rgb_to_ycbcr_slice_scalar(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "RGB buffer length must be a multiple of 3"
    );
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let red = s[0];
        let green = s[1];
        let blue = s[2];
        let y = 0.299 * red + 0.587 * green + 0.114 * blue;
        let cb = 0.5 + (blue - y) * CBCR_B_SCALE;
        let cr = 0.5 + (red - y) * CRCR_R_SCALE;
        d[0] = y;
        d[1] = cb;
        d[2] = cr;
    }
}

/// 인터리브 YCbCr 슬라이스를 RGB로 변환하는 스칼라 구현입니다.
#[inline]
pub fn ycbcr_to_rgb_slice_scalar(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "YCbCr buffer length must be a multiple of 3"
    );
    for (s, d) in src
        .as_chunks::<3>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<3>().0.iter_mut())
    {
        let y = s[0];
        let cb = s[1];
        let cr = s[2];
        let red = y + 1.402 * (cr - 0.5);
        let blue = y + 1.772 * (cb - 0.5);
        let green = (y - 0.299 * red - 0.114 * blue) / 0.587;
        d[0] = red;
        d[1] = green;
        d[2] = blue;
    }
}

pub fn rgb_to_ycbcr_slice_simd(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "RGB buffer length must be a multiple of 3"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 12 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support is checked at runtime and lengths are multiples of 3.
            unsafe {
                rgb_to_ycbcr_slice_avx2(src, dst);
            }
            return;
        }
        if src.len() >= 6 && std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support is checked at runtime and lengths are multiples of 3.
            unsafe {
                rgb_to_ycbcr_slice_sse2(src, dst);
            }
            return;
        }
    }
    rgb_to_ycbcr_slice_scalar(src, dst);
}

pub fn ycbcr_to_rgb_slice_simd(src: &[f64], dst: &mut [f64]) {
    assert_eq!(src.len(), dst.len(), "buffer length mismatch");
    assert_eq!(
        src.len() % 3,
        0,
        "YCbCr buffer length must be a multiple of 3"
    );
    #[cfg(target_arch = "x86_64")]
    {
        if src.len() >= 12 && std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 support is checked at runtime and lengths are multiples of 3.
            unsafe {
                ycbcr_to_rgb_slice_avx2(src, dst);
            }
            return;
        }
        if src.len() >= 6 && std::is_x86_feature_detected!("sse2") {
            // SAFETY: SSE2 support is checked at runtime and lengths are multiples of 3.
            unsafe {
                ycbcr_to_rgb_slice_sse2(src, dst);
            }
            return;
        }
    }
    ycbcr_to_rgb_slice_scalar(src, dst);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scale_chars_to_quanta_sse2(src: &[u8], dst: &mut [Quantum]) {
    use std::arch::x86_64::*;
    let scale = _mm_set1_ps(257.0);
    let mut i = 0;
    let len = src.len();
    while i + 4 <= len {
        // SAFETY: i + 4 <= len is guaranteed by loop condition.
        unsafe {
            let v = _mm_set_epi32(
                i32::from(*src.get_unchecked(i + 3)),
                i32::from(*src.get_unchecked(i + 2)),
                i32::from(*src.get_unchecked(i + 1)),
                i32::from(*src.get_unchecked(i)),
            );
            let f = _mm_mul_ps(_mm_cvtepi32_ps(v), scale);
            _mm_storeu_ps(dst.as_mut_ptr().add(i), f);
        }
        i += 4;
    }
    scale_chars_to_quanta_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_chars_to_quanta_avx2(src: &[u8], dst: &mut [Quantum]) {
    use std::arch::x86_64::*;
    let scale = _mm256_set1_ps(257.0);
    let mut i = 0;
    let len = src.len();
    while i + 8 <= len {
        // SAFETY: i + 8 <= len is guaranteed by loop condition.
        unsafe {
            let v = _mm256_set_epi32(
                i32::from(*src.get_unchecked(i + 7)),
                i32::from(*src.get_unchecked(i + 6)),
                i32::from(*src.get_unchecked(i + 5)),
                i32::from(*src.get_unchecked(i + 4)),
                i32::from(*src.get_unchecked(i + 3)),
                i32::from(*src.get_unchecked(i + 2)),
                i32::from(*src.get_unchecked(i + 1)),
                i32::from(*src.get_unchecked(i)),
            );
            let f = _mm256_mul_ps(_mm256_cvtepi32_ps(v), scale);
            _mm256_storeu_ps(dst.as_mut_ptr().add(i), f);
        }
        i += 8;
    }
    if i + 4 <= len {
        // SAFETY: SSE2 is baseline on x86_64 and AVX2 implies SSE2.
        unsafe {
            scale_chars_to_quanta_sse2(&src[i..], &mut dst[i..]);
        }
    } else {
        scale_chars_to_quanta_scalar(&src[i..], &mut dst[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn scale_quanta_to_chars_sse2(src: &[Quantum], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let zero = _mm_setzero_pd();
    let max_q = _mm_set1_pd(f64::from(QUANTUM_RANGE));
    let inv_257 = _mm_set1_pd(1.0 / 257.0);
    let div_257 = _mm_set1_pd(257.0);
    let half = _mm_set1_pd(0.5);
    let _ = inv_257;

    let mut i = 0;
    let len = src.len();
    while i + 2 <= len {
        // SAFETY: i + 2 <= len is guaranteed by loop condition.
        unsafe {
            let f32_v = _mm_set_ps(0.0, 0.0, *src.get_unchecked(i + 1), *src.get_unchecked(i));
            let f64_v = _mm_cvtps_pd(f32_v);
            let is_valid = _mm_and_pd(_mm_cmpgt_pd(f64_v, zero), _mm_cmpord_pd(f64_v, f64_v));
            let is_hi = _mm_cmpge_pd(f64_v, max_q);
            let scaled = _mm_add_pd(_mm_div_pd(f64_v, div_257), half);
            let mut lanes = [0.0_f64; 2];
            _mm_storeu_pd(lanes.as_mut_ptr(), scaled);
            let valid_mask = _mm_movemask_pd(is_valid);
            let hi_mask = _mm_movemask_pd(is_hi);
            for (lane, &scaled_val) in lanes.iter().enumerate() {
                let b = if (valid_mask & (1 << lane)) == 0 {
                    0
                } else if (hi_mask & (1 << lane)) != 0 {
                    255
                } else {
                    scaled_val as u8
                };
                *dst.get_unchecked_mut(i + lane) = b;
            }
        }
        i += 2;
    }
    scale_quanta_to_chars_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_quanta_to_chars_avx2(src: &[Quantum], dst: &mut [u8]) {
    use std::arch::x86_64::*;
    let zero = _mm256_setzero_pd();
    let max_q = _mm256_set1_pd(f64::from(QUANTUM_RANGE));
    let div_257 = _mm256_set1_pd(257.0);
    let half = _mm256_set1_pd(0.5);

    let mut i = 0;
    let len = src.len();
    while i + 4 <= len {
        // SAFETY: i + 4 <= len is guaranteed by loop condition.
        unsafe {
            let f32_v = _mm_loadu_ps(src.as_ptr().add(i));
            let f64_v = _mm256_cvtps_pd(f32_v);
            let is_valid = _mm256_and_pd(
                _mm256_cmp_pd::<_CMP_GT_OQ>(f64_v, zero),
                _mm256_cmp_pd::<_CMP_ORD_Q>(f64_v, f64_v),
            );
            let is_hi = _mm256_cmp_pd::<_CMP_GE_OQ>(f64_v, max_q);
            let scaled = _mm256_add_pd(_mm256_div_pd(f64_v, div_257), half);
            let mut lanes = [0.0_f64; 4];
            _mm256_storeu_pd(lanes.as_mut_ptr(), scaled);
            let valid_mask = _mm256_movemask_pd(is_valid);
            let hi_mask = _mm256_movemask_pd(is_hi);
            for (lane, &scaled_val) in lanes.iter().enumerate() {
                let b = if (valid_mask & (1 << lane)) == 0 {
                    0
                } else if (hi_mask & (1 << lane)) != 0 {
                    255
                } else {
                    scaled_val as u8
                };
                *dst.get_unchecked_mut(i + lane) = b;
            }
        }
        i += 4;
    }
    scale_quanta_to_chars_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn convolve_accumulate_sse2(acc: &mut [f64], src: &[Quantum], weight: f64) {
    use std::arch::x86_64::*;
    let w = _mm_set1_pd(weight);
    let mut i = 0;
    let len = acc.len();
    while i + 2 <= len {
        // SAFETY: i + 2 <= len is guaranteed by loop condition.
        unsafe {
            let s32 = _mm_set_ps(0.0, 0.0, *src.get_unchecked(i + 1), *src.get_unchecked(i));
            let s64 = _mm_cvtps_pd(s32);
            let a = _mm_loadu_pd(acc.as_ptr().add(i));
            let res = _mm_add_pd(a, _mm_mul_pd(w, s64));
            _mm_storeu_pd(acc.as_mut_ptr().add(i), res);
        }
        i += 2;
    }
    convolve_accumulate_scalar(&mut acc[i..], &src[i..], weight);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn convolve_accumulate_avx2(acc: &mut [f64], src: &[Quantum], weight: f64) {
    use std::arch::x86_64::*;
    let w = _mm256_set1_pd(weight);
    let mut i = 0;
    let len = acc.len();
    while i + 4 <= len {
        // SAFETY: i + 4 <= len is guaranteed by loop condition.
        unsafe {
            let s32 = _mm_loadu_ps(src.as_ptr().add(i));
            let s64 = _mm256_cvtps_pd(s32);
            let a = _mm256_loadu_pd(acc.as_ptr().add(i));
            let res = _mm256_add_pd(a, _mm256_mul_pd(w, s64));
            _mm256_storeu_pd(acc.as_mut_ptr().add(i), res);
        }
        i += 4;
    }
    convolve_accumulate_scalar(&mut acc[i..], &src[i..], weight);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn rgb_to_ycbcr_slice_sse2(src: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let c_r = _mm_set1_pd(0.299);
    let c_g = _mm_set1_pd(0.587);
    let c_b = _mm_set1_pd(0.114);
    let half = _mm_set1_pd(0.5);
    let b_scale = _mm_set1_pd(CBCR_B_SCALE);
    let r_scale = _mm_set1_pd(CRCR_R_SCALE);

    let mut i = 0;
    let len = src.len();
    while i + 6 <= len {
        // SAFETY: i + 6 <= len is guaranteed by loop condition.
        unsafe {
            let r = _mm_set_pd(*src.get_unchecked(i + 3), *src.get_unchecked(i));
            let g = _mm_set_pd(*src.get_unchecked(i + 4), *src.get_unchecked(i + 1));
            let b = _mm_set_pd(*src.get_unchecked(i + 5), *src.get_unchecked(i + 2));

            let y = _mm_add_pd(
                _mm_add_pd(_mm_mul_pd(c_r, r), _mm_mul_pd(c_g, g)),
                _mm_mul_pd(c_b, b),
            );
            let cb = _mm_add_pd(half, _mm_mul_pd(_mm_sub_pd(b, y), b_scale));
            let cr = _mm_add_pd(half, _mm_mul_pd(_mm_sub_pd(r, y), r_scale));

            let mut y_arr = [0.0; 2];
            let mut cb_arr = [0.0; 2];
            let mut cr_arr = [0.0; 2];
            _mm_storeu_pd(y_arr.as_mut_ptr(), y);
            _mm_storeu_pd(cb_arr.as_mut_ptr(), cb);
            _mm_storeu_pd(cr_arr.as_mut_ptr(), cr);

            *dst.get_unchecked_mut(i) = y_arr[0];
            *dst.get_unchecked_mut(i + 1) = cb_arr[0];
            *dst.get_unchecked_mut(i + 2) = cr_arr[0];
            *dst.get_unchecked_mut(i + 3) = y_arr[1];
            *dst.get_unchecked_mut(i + 4) = cb_arr[1];
            *dst.get_unchecked_mut(i + 5) = cr_arr[1];
        }
        i += 6;
    }
    rgb_to_ycbcr_slice_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn rgb_to_ycbcr_slice_avx2(src: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let c_r = _mm256_set1_pd(0.299);
    let c_g = _mm256_set1_pd(0.587);
    let c_b = _mm256_set1_pd(0.114);
    let half = _mm256_set1_pd(0.5);
    let b_scale = _mm256_set1_pd(CBCR_B_SCALE);
    let r_scale = _mm256_set1_pd(CRCR_R_SCALE);

    let mut i = 0;
    let len = src.len();
    while i + 12 <= len {
        // SAFETY: i + 12 <= len is guaranteed by loop condition.
        unsafe {
            let r = _mm256_set_pd(
                *src.get_unchecked(i + 9),
                *src.get_unchecked(i + 6),
                *src.get_unchecked(i + 3),
                *src.get_unchecked(i),
            );
            let g = _mm256_set_pd(
                *src.get_unchecked(i + 10),
                *src.get_unchecked(i + 7),
                *src.get_unchecked(i + 4),
                *src.get_unchecked(i + 1),
            );
            let b = _mm256_set_pd(
                *src.get_unchecked(i + 11),
                *src.get_unchecked(i + 8),
                *src.get_unchecked(i + 5),
                *src.get_unchecked(i + 2),
            );

            let y = _mm256_add_pd(
                _mm256_add_pd(_mm256_mul_pd(c_r, r), _mm256_mul_pd(c_g, g)),
                _mm256_mul_pd(c_b, b),
            );
            let cb = _mm256_add_pd(half, _mm256_mul_pd(_mm256_sub_pd(b, y), b_scale));
            let cr = _mm256_add_pd(half, _mm256_mul_pd(_mm256_sub_pd(r, y), r_scale));

            let mut y_arr = [0.0; 4];
            let mut cb_arr = [0.0; 4];
            let mut cr_arr = [0.0; 4];
            _mm256_storeu_pd(y_arr.as_mut_ptr(), y);
            _mm256_storeu_pd(cb_arr.as_mut_ptr(), cb);
            _mm256_storeu_pd(cr_arr.as_mut_ptr(), cr);

            for lane in 0..4 {
                *dst.get_unchecked_mut(i + lane * 3) = y_arr[lane];
                *dst.get_unchecked_mut(i + lane * 3 + 1) = cb_arr[lane];
                *dst.get_unchecked_mut(i + lane * 3 + 2) = cr_arr[lane];
            }
        }
        i += 12;
    }
    rgb_to_ycbcr_slice_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn ycbcr_to_rgb_slice_sse2(src: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let half = _mm_set1_pd(0.5);
    let c_cr = _mm_set1_pd(1.402);
    let c_cb = _mm_set1_pd(1.772);
    let c_r = _mm_set1_pd(0.299);
    let c_b = _mm_set1_pd(0.114);
    let c_g = _mm_set1_pd(0.587);

    let mut i = 0;
    let len = src.len();
    while i + 6 <= len {
        // SAFETY: i + 6 <= len is guaranteed by loop condition.
        unsafe {
            let y = _mm_set_pd(*src.get_unchecked(i + 3), *src.get_unchecked(i));
            let cb = _mm_set_pd(*src.get_unchecked(i + 4), *src.get_unchecked(i + 1));
            let cr = _mm_set_pd(*src.get_unchecked(i + 5), *src.get_unchecked(i + 2));

            let r = _mm_add_pd(y, _mm_mul_pd(c_cr, _mm_sub_pd(cr, half)));
            let b = _mm_add_pd(y, _mm_mul_pd(c_cb, _mm_sub_pd(cb, half)));
            let g = _mm_div_pd(
                _mm_sub_pd(_mm_sub_pd(y, _mm_mul_pd(c_r, r)), _mm_mul_pd(c_b, b)),
                c_g,
            );

            let mut r_arr = [0.0; 2];
            let mut g_arr = [0.0; 2];
            let mut b_arr = [0.0; 2];
            _mm_storeu_pd(r_arr.as_mut_ptr(), r);
            _mm_storeu_pd(g_arr.as_mut_ptr(), g);
            _mm_storeu_pd(b_arr.as_mut_ptr(), b);

            *dst.get_unchecked_mut(i) = r_arr[0];
            *dst.get_unchecked_mut(i + 1) = g_arr[0];
            *dst.get_unchecked_mut(i + 2) = b_arr[0];
            *dst.get_unchecked_mut(i + 3) = r_arr[1];
            *dst.get_unchecked_mut(i + 4) = g_arr[1];
            *dst.get_unchecked_mut(i + 5) = b_arr[1];
        }
        i += 6;
    }
    ycbcr_to_rgb_slice_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn ycbcr_to_rgb_slice_avx2(src: &[f64], dst: &mut [f64]) {
    use std::arch::x86_64::*;
    let half = _mm256_set1_pd(0.5);
    let c_cr = _mm256_set1_pd(1.402);
    let c_cb = _mm256_set1_pd(1.772);
    let c_r = _mm256_set1_pd(0.299);
    let c_b = _mm256_set1_pd(0.114);
    let c_g = _mm256_set1_pd(0.587);

    let mut i = 0;
    let len = src.len();
    while i + 12 <= len {
        // SAFETY: i + 12 <= len is guaranteed by loop condition.
        unsafe {
            let y = _mm256_set_pd(
                *src.get_unchecked(i + 9),
                *src.get_unchecked(i + 6),
                *src.get_unchecked(i + 3),
                *src.get_unchecked(i),
            );
            let cb = _mm256_set_pd(
                *src.get_unchecked(i + 10),
                *src.get_unchecked(i + 7),
                *src.get_unchecked(i + 4),
                *src.get_unchecked(i + 1),
            );
            let cr = _mm256_set_pd(
                *src.get_unchecked(i + 11),
                *src.get_unchecked(i + 8),
                *src.get_unchecked(i + 5),
                *src.get_unchecked(i + 2),
            );

            let r = _mm256_add_pd(y, _mm256_mul_pd(c_cr, _mm256_sub_pd(cr, half)));
            let b = _mm256_add_pd(y, _mm256_mul_pd(c_cb, _mm256_sub_pd(cb, half)));
            let g = _mm256_div_pd(
                _mm256_sub_pd(
                    _mm256_sub_pd(y, _mm256_mul_pd(c_r, r)),
                    _mm256_mul_pd(c_b, b),
                ),
                c_g,
            );

            let mut r_arr = [0.0; 4];
            let mut g_arr = [0.0; 4];
            let mut b_arr = [0.0; 4];
            _mm256_storeu_pd(r_arr.as_mut_ptr(), r);
            _mm256_storeu_pd(g_arr.as_mut_ptr(), g);
            _mm256_storeu_pd(b_arr.as_mut_ptr(), b);

            for lane in 0..4 {
                *dst.get_unchecked_mut(i + lane * 3) = r_arr[lane];
                *dst.get_unchecked_mut(i + lane * 3 + 1) = g_arr[lane];
                *dst.get_unchecked_mut(i + lane * 3 + 2) = b_arr[lane];
            }
        }
        i += 12;
    }
    ycbcr_to_rgb_slice_scalar(&src[i..], &mut dst[i..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn char_quantum_simd_matches_scalar_bitwise() {
        let chars: Vec<u8> = (0u8..=255).collect();
        let mut q_scalar = vec![0.0_f32; chars.len()];
        let mut q_simd = vec![0.0_f32; chars.len()];
        scale_chars_to_quanta_scalar(&chars, &mut q_scalar);
        scale_chars_to_quanta(&chars, &mut q_simd);
        for (i, (a, b)) in q_scalar.iter().zip(q_simd.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "char->quantum mismatch at {i}");
        }

        let mut test_q = q_scalar.clone();
        test_q.extend_from_slice(&[
            -10.0,
            0.0,
            128.4,
            128.5,
            65534.9,
            65535.0,
            70000.0,
            f32::NAN,
        ]);
        let mut c_scalar = vec![0u8; test_q.len()];
        let mut c_simd = vec![0u8; test_q.len()];
        scale_quanta_to_chars_scalar(&test_q, &mut c_scalar);
        scale_quanta_to_chars(&test_q, &mut c_simd);
        assert_eq!(c_scalar, c_simd);
    }

    #[test]
    fn convolve_accumulate_simd_matches_scalar_bitwise() {
        for ch in [1usize, 3, 4, 5, 7, 8] {
            let src: Vec<Quantum> = (0..ch).map(|i| (i as f32) * 1234.5 + 17.25).collect();
            let weights = [0.25_f64, -0.125, 0.75, 0.125];
            let mut acc_scalar = vec![0.0_f64; ch];
            let mut acc_simd = vec![0.0_f64; ch];
            for &w in &weights {
                convolve_accumulate_scalar(&mut acc_scalar, &src, w);
                convolve_accumulate(&mut acc_simd, &src, w);
            }
            for c in 0..ch {
                assert_eq!(
                    acc_scalar[c].to_bits(),
                    acc_simd[c].to_bits(),
                    "convolve mismatch for ch={ch} c={c}"
                );
            }
        }
    }

    #[test]
    fn ycbcr_simd_matches_scalar_bitwise() {
        let mut src = Vec::with_capacity(19 * 3);
        for i in 0..19 {
            let t = i as f64 / 18.0;
            src.push(t);
            src.push((t * 0.7 + 0.15).clamp(0.0, 1.0));
            src.push((1.0 - t * 0.8).clamp(0.0, 1.0));
        }

        let mut y_scalar = vec![0.0_f64; src.len()];
        let mut y_simd = vec![0.0_f64; src.len()];
        rgb_to_ycbcr_slice_scalar(&src, &mut y_scalar);
        rgb_to_ycbcr_slice_simd(&src, &mut y_simd);
        for (i, (a, b)) in y_scalar.iter().zip(y_simd.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "rgb->ycbcr mismatch at {i}");
        }

        let mut r_scalar = vec![0.0_f64; src.len()];
        let mut r_simd = vec![0.0_f64; src.len()];
        ycbcr_to_rgb_slice_scalar(&y_scalar, &mut r_scalar);
        ycbcr_to_rgb_slice_simd(&y_simd, &mut r_simd);
        for (i, (a, b)) in r_scalar.iter().zip(r_simd.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "ycbcr->rgb mismatch at {i}");
        }
    }
}
