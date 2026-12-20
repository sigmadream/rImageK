//! ImageMagick 7의 Q16 HDRI 픽셀 샘플 표현(`Quantum = f32`)과 각 비트 심도 간 스케일링 변환을 제공합니다.
//!
//! 내부 픽셀 값은 0.0~65535.0(`QUANTUM_RANGE`) 범위를 기준으로 하며, 부동소수점 HDRI 표현 덕분에
//! 필터링이나 보간 중간 단계에서 범위를 벗어나는 값도 정밀하게 유지할 수 있습니다.

/// 단일 채널 픽셀 샘플의 내부 표현 타입입니다(Q16 HDRI, 32비트 부동소수점).
pub type Quantum = f32;

/// 기본 퀀텀 비트 심도(16비트)입니다.
pub const QUANTUM_DEPTH: u8 = 16;
/// `Quantum`(`f32`) 기준 최대 밝기 값(65535.0)입니다.
pub const QUANTUM_RANGE: f32 = 65535.0;
/// `f64` 연산 시 사용하는 최대 밝기 값(65535.0)입니다.
pub const QUANTUM_RANGE_F64: f64 = 65535.0;
/// `u16` 기준 최대 밝기 값(65535)입니다.
pub const QUANTUM_MAX_U16: u16 = 65535;

/// 8비트 정수(0~255)를 Q16 범위(0~65535)로 매핑하는 배율입니다(65535 / 255 = 257).
const U8_TO_QUANTUM_SCALE: f32 = 257.0;
const U8_TO_QUANTUM_SCALE_F64: f64 = 257.0;
/// 32비트 정수(0~u32::MAX)와 Q16 범위(0~65535) 간 변환 배율입니다(4294967295 / 65535 = 65537).
const U32_TO_QUANTUM_SCALE: f64 = 65537.0;

/// `f64` 값을 `0.0..=QUANTUM_RANGE` 범위로 잘라(clamp) `Quantum`으로 변환합니다. `NaN`은 `0.0`으로 처리합니다.
#[inline]
pub fn clamp_to_quantum(value: f64) -> Quantum {
    if value.is_nan() || value <= 0.0 {
        return 0.0;
    }
    if value >= QUANTUM_RANGE_F64 {
        return QUANTUM_RANGE;
    }
    value as Quantum
}

/// `f64` 값을 `0..=65535` 범위로 잘라 반올림한 `u16`으로 변환합니다. `NaN`은 `0`으로 처리합니다.
#[inline]
pub fn clamp_to_u16(value: f64) -> u16 {
    if value.is_nan() || value <= 0.0 {
        return 0;
    }
    if value >= QUANTUM_RANGE_F64 {
        return QUANTUM_MAX_U16;
    }
    (value + 0.5) as u16
}

/// 8비트 채널 값(`0..=255`)을 `Quantum`(`0.0..=65535.0`)으로 변환합니다.
#[inline]
pub fn scale_char_to_quantum(value: u8) -> Quantum {
    (value as f32) * U8_TO_QUANTUM_SCALE
}

/// `Quantum` 값을 반올림 및 클램핑하여 8비트 채널 값(`0..=255`)으로 변환합니다.
#[inline]
pub fn scale_quantum_to_char(quantum: Quantum) -> u8 {
    if quantum.is_nan() || quantum <= 0.0 {
        return 0;
    }
    if quantum >= QUANTUM_RANGE {
        return 255;
    }
    ((quantum as f64 / U8_TO_QUANTUM_SCALE_F64) + 0.5) as u8
}

/// 16비트 채널 값(`0..=65535`)을 `Quantum`으로 변환합니다.
#[inline]
pub fn scale_short_to_quantum(value: u16) -> Quantum {
    value as Quantum
}

/// `Quantum` 값을 16비트 채널 값(`0..=65535`)으로 변환합니다.
#[inline]
pub fn scale_quantum_to_short(quantum: Quantum) -> u16 {
    clamp_to_u16(quantum as f64)
}

/// 32비트 부호 없는 정수(`0..=u32::MAX`)를 `Quantum` 범위로 축소 변환합니다.
#[inline]
pub fn scale_long_to_quantum(value: u32) -> Quantum {
    ((value as f64) / U32_TO_QUANTUM_SCALE) as Quantum
}

/// `Quantum` 값을 32비트 부호 없는 정수(`0..=u32::MAX`)로 확대 변환합니다.
#[inline]
pub fn scale_quantum_to_long(quantum: Quantum) -> u32 {
    if quantum.is_nan() || quantum <= 0.0 {
        return 0;
    }
    if quantum >= QUANTUM_RANGE {
        return u32::MAX;
    }
    ((quantum as f64) * U32_TO_QUANTUM_SCALE + 0.5) as u32
}

/// 정규화된 `f32` 값(일반적으로 `0.0..=1.0`, HDRI 범위 허용)을 `Quantum`으로 변환합니다.
#[inline]
pub fn scale_float_to_quantum(value: f32) -> Quantum {
    if value.is_nan() {
        return 0.0;
    }
    value * QUANTUM_RANGE
}

/// `Quantum` 값을 정규화된 `f32` 범위로 변환합니다.
#[inline]
pub fn scale_quantum_to_float(quantum: Quantum) -> f32 {
    if quantum.is_nan() {
        return 0.0;
    }
    quantum / QUANTUM_RANGE
}

/// 정규화된 `f64` 값을 `Quantum`으로 변환합니다.
#[inline]
pub fn scale_double_to_quantum(value: f64) -> Quantum {
    if value.is_nan() {
        return 0.0;
    }
    (value * QUANTUM_RANGE_F64) as Quantum
}

/// `Quantum` 값을 정규화된 `f64` 범위로 변환합니다.
#[inline]
pub fn scale_quantum_to_double(quantum: Quantum) -> f64 {
    if quantum.is_nan() {
        return 0.0;
    }
    (quantum as f64) / QUANTUM_RANGE_F64
}

/// 임의의 최대값(`maxval`, 예: PNM 헤더의 maxval) 기준 정수 샘플을 `Quantum`으로 변환합니다.
#[inline]
pub fn scale_maxval_to_quantum(value: u16, maxval: u16) -> Quantum {
    if maxval == 0 {
        return 0.0;
    }
    if maxval == 255 {
        return scale_char_to_quantum(value.min(255) as u8);
    }
    if maxval == QUANTUM_MAX_U16 {
        return value as Quantum;
    }
    let clamped = value.min(maxval) as f64;
    ((clamped * QUANTUM_RANGE_F64) / (maxval as f64)) as Quantum
}

/// `Quantum` 값을 임의의 최대값(`maxval`) 기준 정수 샘플로 변환합니다.
#[inline]
pub fn scale_quantum_to_maxval(quantum: Quantum, maxval: u16) -> u16 {
    if maxval == 0 || quantum.is_nan() || quantum <= 0.0 {
        return 0;
    }
    if quantum >= QUANTUM_RANGE {
        return maxval;
    }
    if maxval == 255 {
        return scale_quantum_to_char(quantum) as u16;
    }
    if maxval == QUANTUM_MAX_U16 {
        return clamp_to_u16(quantum as f64);
    }
    (((quantum as f64) * (maxval as f64)) / QUANTUM_RANGE_F64 + 0.5) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clamp_handles_nan_bounds_and_rounding() {
        assert_eq!(clamp_to_quantum(-0.5), 0.0);
        assert_eq!(clamp_to_quantum(f64::NEG_INFINITY), 0.0);
        assert_eq!(clamp_to_quantum(f64::NAN), 0.0);
        assert_eq!(clamp_to_quantum(70000.0), QUANTUM_RANGE);
        assert_eq!(clamp_to_quantum(f64::INFINITY), QUANTUM_RANGE);
        assert_eq!(clamp_to_quantum(1234.5), 1234.5);

        assert_eq!(clamp_to_u16(-10.0), 0);
        assert_eq!(clamp_to_u16(f64::NAN), 0);
        assert_eq!(clamp_to_u16(f64::INFINITY), QUANTUM_MAX_U16);
        assert_eq!(clamp_to_u16(0.4999), 0);
        assert_eq!(clamp_to_u16(0.5), 1);
        assert_eq!(clamp_to_u16(100.4999), 100);
        assert_eq!(clamp_to_u16(100.5), 101);
        assert_eq!(clamp_to_u16(65535.4), 65535);
    }

    #[test]
    fn u8_and_u16_roundtrip_preserve_values() {
        assert_eq!(scale_char_to_quantum(0), 0.0);
        assert_eq!(scale_char_to_quantum(255), QUANTUM_RANGE);
        for v in 0u8..=255 {
            let q = scale_char_to_quantum(v);
            assert_eq!(scale_quantum_to_char(q), v, "u8 roundtrip failed for {v}");
        }

        assert_eq!(scale_quantum_to_char(-5.0), 0);
        assert_eq!(scale_quantum_to_char(f32::NAN), 0);
        assert_eq!(scale_quantum_to_char(70000.0), 255);

        for v in [0u16, 1, 255, 256, 32767, 32768, 65535] {
            let q = scale_short_to_quantum(v);
            assert_eq!(scale_quantum_to_short(q), v);
        }
    }

    #[test]
    fn u32_and_floating_point_scaling_preserve_hdri() {
        assert_eq!(scale_quantum_to_long(0.0), 0);
        assert_eq!(scale_quantum_to_long(QUANTUM_RANGE), u32::MAX);
        assert_eq!(scale_long_to_quantum(u32::MAX), QUANTUM_RANGE);

        assert_eq!(scale_float_to_quantum(f32::NAN), 0.0);
        assert_eq!(scale_quantum_to_float(f32::NAN), 0.0);
        assert_eq!(scale_quantum_to_float(scale_float_to_quantum(0.5)), 0.5);
        assert_eq!(scale_float_to_quantum(1.5), 1.5 * QUANTUM_RANGE);

        assert_eq!(scale_double_to_quantum(f64::NAN), 0.0);
        assert_eq!(scale_quantum_to_double(f32::NAN), 0.0);
        assert!((scale_quantum_to_double(scale_double_to_quantum(0.25)) - 0.25).abs() < 1e-6);
        assert!((scale_quantum_to_double(scale_double_to_quantum(-0.25)) + 0.25).abs() < 1e-6);
    }

    #[test]
    fn maxval_scaling_handles_zero_and_arbitrary_depths() {
        assert_eq!(scale_maxval_to_quantum(10, 0), 0.0);
        assert_eq!(scale_quantum_to_maxval(1000.0, 0), 0);

        assert_eq!(scale_maxval_to_quantum(255, 255), QUANTUM_RANGE);
        assert_eq!(scale_quantum_to_maxval(QUANTUM_RANGE, 255), 255);
        assert_eq!(scale_maxval_to_quantum(65535, 65535), QUANTUM_RANGE);
        assert_eq!(scale_quantum_to_maxval(QUANTUM_RANGE, 65535), 65535);

        for v in 0u16..=15 {
            let q = scale_maxval_to_quantum(v, 15);
            assert_eq!(scale_quantum_to_maxval(q, 15), v);
        }
        assert_eq!(scale_maxval_to_quantum(20, 15), QUANTUM_RANGE);
    }
}
