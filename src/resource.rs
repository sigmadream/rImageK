//! 비정상적으로 큰 이미지 헤더(Image Bomb)로 인한 과도한 메모리 할당을 막기 위한 리소스 제한 모듈입니다.

use crate::error::{Error, Result};

/// 기본 최대 이미지 너비(16,384픽셀)입니다.
const DEFAULT_MAX_DIMENSION: usize = 1 << 14;
/// 기본 최대 픽셀 버퍼 메모리 한도(256 MiB)입니다.
const DEFAULT_MAX_MEMORY_BYTES: u64 = 256 * 1024 * 1024;

/// 이미지 디코딩 및 할당 시 허용할 최대 해상도와 메모리 상한을 정의합니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResourceLimits {
    /// 허용되는 최대 이미지 너비(픽셀 단위)입니다.
    pub max_width: usize,
    /// 허용되는 최대 이미지 높이(픽셀 단위)입니다.
    pub max_height: usize,
    /// 단일 픽셀 버퍼에 허용되는 최대 메모리 크기(바이트 단위)입니다.
    pub max_memory: u64,
}

impl Default for ResourceLimits {
    fn default() -> Self {
        Self {
            max_width: DEFAULT_MAX_DIMENSION,
            max_height: DEFAULT_MAX_DIMENSION,
            max_memory: DEFAULT_MAX_MEMORY_BYTES,
        }
    }
}

impl ResourceLimits {
    /// 이미지 너비와 높이가 설정된 상한 이내인지 검사합니다.
    pub fn check_dimensions(&self, width: usize, height: usize) -> Result<()> {
        if width as u64 > self.max_width as u64 {
            return Err(Error::ResourceLimitExceeded {
                resource: "width",
                requested: width as u64,
                limit: self.max_width as u64,
            });
        }
        if height as u64 > self.max_height as u64 {
            return Err(Error::ResourceLimitExceeded {
                resource: "height",
                requested: height as u64,
                limit: self.max_height as u64,
            });
        }
        Ok(())
    }

    /// 해상도 제한을 검사하고, 픽셀 버퍼 할당에 필요한 바이트 수가 `max_memory` 이하인지 확인합니다.
    ///
    /// 곱셈 과정에서 정수 오버플로가 발생하면 `Error::AllocationOverflow`를 반환합니다.
    pub fn check_memory(&self, width: usize, height: usize, channels: usize) -> Result<()> {
        self.check_dimensions(width, height)?;
        let pixels = width.checked_mul(height).ok_or(Error::AllocationOverflow)?;
        let samples = pixels
            .checked_mul(channels)
            .ok_or(Error::AllocationOverflow)?;
        let bytes = (samples as u64)
            .checked_mul(std::mem::size_of::<crate::quantum::Quantum>() as u64)
            .ok_or(Error::AllocationOverflow)?;
        if bytes > self.max_memory {
            return Err(Error::ResourceLimitExceeded {
                resource: "memory",
                requested: bytes,
                limit: self.max_memory,
            });
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn limits_reject_oversized_headers_before_allocation() {
        let limits = ResourceLimits::default();
        assert!(limits.check_memory(70, 46, 3).is_ok());
        assert!(matches!(
            limits.check_memory(20000, 10, 3),
            Err(Error::ResourceLimitExceeded {
                resource: "width",
                ..
            })
        ));
        assert!(matches!(
            limits.check_memory(10, 20000, 3),
            Err(Error::ResourceLimitExceeded {
                resource: "height",
                ..
            })
        ));
        let tiny = ResourceLimits {
            max_memory: 1024,
            ..ResourceLimits::default()
        };
        assert!(matches!(
            tiny.check_memory(100, 100, 4),
            Err(Error::ResourceLimitExceeded {
                resource: "memory",
                ..
            })
        ));
    }
}
