//! 이미지 경계 바깥 좌표를 참조할 때 사용할 가상 픽셀(virtual pixel) 정책을 정의합니다.

use crate::quantum::{QUANTUM_RANGE, Quantum};

/// 디더링(dither) 가상 픽셀의 결정적 좌표 해싱에 사용하는 SplitMix64 상수입니다.
const HASH_MUL_X: u64 = 0x9E37_79B9_7F4A_7C15;
const HASH_MUL_Y: u64 = 0xBF58_476D_1CE4_E5B9;
const HASH_MIX_MUL: u64 = 0x94D0_49BB_1331_11EB;
/// 디더링 시 가장자리 좌표에 적용할 의사난수 오프셋 범위(-16..=15) 마스크입니다.
const DITHER_OFFSET_MASK: u64 = 0x1F;
const DITHER_OFFSET_BIAS: isize = 16;

/// 이미지 바깥 좌표를 조회할 때 적용하는 경계 처리 방식입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum VirtualPixelMethod {
    /// 가장 가까운 경계 픽셀 값을 반복합니다(기본값).
    #[default]
    Edge,
    /// 이미지에 설정된 배경색을 반환합니다.
    Background,
    /// 완전 투명한 검정(`[0, 0, 0, 0]`)을 반환합니다.
    Transparent,
    /// 불투명 검정을 반환합니다.
    Black,
    /// 불투명 흰색을 반환합니다.
    White,
    /// 불투명 중간 회색(50%)을 반환합니다.
    Gray,
    /// 경계를 기준으로 이미지를 거울처럼 반사하여 매핑합니다.
    Mirror,
    /// 이미지를 타일처럼 주기적으로 반복하여 매핑합니다.
    Tile,
    /// 가장자리 주변 픽셀을 결정적 해시 오프셋으로 무작위 선택합니다.
    Dither,
}

/// 가상 픽셀 해석 결과입니다.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum VirtualPixelLookup {
    /// 실제 이미지 내부의 유효한 픽셀 좌표로 매핑되었습니다.
    InBounds { x: usize, y: usize },
    /// 고정된 RGBA 상수 색상을 사용합니다.
    Constant([Quantum; 4]),
}

/// 좌표를 `[0, extent - 1]` 범위로 고정합니다(`Edge` 정책).
#[inline]
pub fn edge_coord(coord: isize, extent: usize) -> usize {
    if extent == 0 {
        return 0;
    }
    if coord < 0 {
        0
    } else if (coord as usize) >= extent {
        extent - 1
    } else {
        coord as usize
    }
}

/// 좌표를 `extent` 주기로 감싸(wrap) `[0, extent - 1]` 범위로 매핑합니다(`Tile` 정책).
#[inline]
pub fn tile_coord(coord: isize, extent: usize) -> usize {
    if extent == 0 {
        return 0;
    }
    coord.rem_euclid(extent as isize) as usize
}

/// 좌표를 `2 * extent` 주기의 거울 반사 패턴으로 매핑합니다(`Mirror` 정책).
#[inline]
pub fn mirror_coord(coord: isize, extent: usize) -> usize {
    if extent <= 1 {
        return 0;
    }
    let period = (extent as isize) * 2;
    let wrapped = coord.rem_euclid(period) as usize;
    if wrapped < extent {
        wrapped
    } else {
        (2 * extent - 1) - wrapped
    }
}

/// `(x, y)` 좌표로부터 항상 동일한 64비트 해시 값을 생성합니다.
#[inline]
fn deterministic_hash(x: isize, y: isize) -> u64 {
    let mut hash =
        (x as i64 as u64).wrapping_mul(HASH_MUL_X) ^ (y as i64 as u64).wrapping_mul(HASH_MUL_Y);
    hash ^= hash >> 30;
    hash = hash.wrapping_mul(HASH_MUL_Y);
    hash ^= hash >> 27;
    hash = hash.wrapping_mul(HASH_MIX_MUL);
    hash ^ (hash >> 31)
}

/// 주어진 `(x, y)` 좌표가 이미지 내부인지 확인하고, 외부라면 `method` 정책에 따라 해석합니다.
pub fn resolve_virtual_pixel(
    method: VirtualPixelMethod,
    x: isize,
    y: isize,
    width: usize,
    height: usize,
    background: [Quantum; 4],
) -> VirtualPixelLookup {
    if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
        return VirtualPixelLookup::InBounds {
            x: x as usize,
            y: y as usize,
        };
    }

    match method {
        VirtualPixelMethod::Edge => VirtualPixelLookup::InBounds {
            x: edge_coord(x, width),
            y: edge_coord(y, height),
        },
        VirtualPixelMethod::Background => VirtualPixelLookup::Constant(background),
        VirtualPixelMethod::Transparent => VirtualPixelLookup::Constant([0.0, 0.0, 0.0, 0.0]),
        VirtualPixelMethod::Black => VirtualPixelLookup::Constant([0.0, 0.0, 0.0, QUANTUM_RANGE]),
        VirtualPixelMethod::White => VirtualPixelLookup::Constant([
            QUANTUM_RANGE,
            QUANTUM_RANGE,
            QUANTUM_RANGE,
            QUANTUM_RANGE,
        ]),
        VirtualPixelMethod::Gray => {
            let half = QUANTUM_RANGE * 0.5;
            VirtualPixelLookup::Constant([half, half, half, QUANTUM_RANGE])
        }
        VirtualPixelMethod::Mirror => VirtualPixelLookup::InBounds {
            x: mirror_coord(x, width),
            y: mirror_coord(y, height),
        },
        VirtualPixelMethod::Tile => VirtualPixelLookup::InBounds {
            x: tile_coord(x, width),
            y: tile_coord(y, height),
        },
        VirtualPixelMethod::Dither => {
            let clamped_x = edge_coord(x, width) as isize;
            let clamped_y = edge_coord(y, height) as isize;
            let hash = deterministic_hash(x, y);
            let offset_x = ((hash & DITHER_OFFSET_MASK) as isize) - DITHER_OFFSET_BIAS;
            let offset_y = (((hash >> 5) & DITHER_OFFSET_MASK) as isize) - DITHER_OFFSET_BIAS;
            VirtualPixelLookup::InBounds {
                x: edge_coord(clamped_x + offset_x, width),
                y: edge_coord(clamped_y + offset_y, height),
            }
        }
    }
}
