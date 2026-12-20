//! 라이브러리 전역에서 사용하는 에러 타입과 `Result` 별칭을 정의합니다.

use std::fmt;
use std::io;

/// `rimagemagick`의 모든 실패 가능한 연산이 반환하는 표준 결과 타입입니다.
pub type Result<T> = std::result::Result<T, Error>;

/// 이미지 읽기/쓰기, 픽셀 접근, 기하 변환, 리소스 제한, CUDA 실행 중 발생할 수 있는 에러 목록입니다.
#[derive(Debug)]
pub enum Error {
    /// 파일 또는 스트림 입출력 중 발생한 시스템 에러입니다.
    Io(io::Error),
    /// 너비나 높이가 0이거나 허용되지 않는 이미지 크기입니다.
    InvalidDimensions { width: usize, height: usize },
    /// 지원하지 않는 채널 수(예: 0 또는 4 초과)입니다.
    InvalidChannelCount(usize),
    /// 이미지 범위를 벗어난 픽셀 좌표 접근입니다.
    OutOfBounds {
        x: isize,
        y: isize,
        width: usize,
        height: usize,
    },
    /// 픽셀 버퍼 바이트 크기 계산 중 정수 오버플로가 발생했습니다.
    AllocationOverflow,
    /// 지원하지 않는 이미지 포맷입니다.
    UnsupportedFormat(String),
    /// 헤더나 데이터가 손상된 이미지입니다.
    CorruptImage(String),
    /// 함수에 전달된 인자 값이 올바르지 않습니다.
    InvalidArgument(String),
    /// 비교 테스트에 필요한 원본 `magick` 실행 파일을 찾을 수 없습니다.
    OracleUnavailable(String),
    /// 원본 `magick` 실행 파일이 0이 아닌 종료 코드로 실패했습니다.
    OracleFailed { status: Option<i32>, stderr: String },
    /// 두 이미지의 픽셀 비교 결과가 허용 오차를 초과했습니다.
    ComparisonFailed(String),
    /// `ResourceLimits`에 설정된 최대 너비, 높이 또는 메모리 한도를 초과했습니다.
    ResourceLimitExceeded {
        resource: &'static str,
        requested: u64,
        limit: u64,
    },
    /// 현재 백엔드에서 지원하지 않는 인코딩/디코딩 옵션입니다.
    UnsupportedOption(String),
    /// CUDA 드라이버, NVRTC 컴파일 또는 GPU 커널 실행 중 발생한 에러입니다.
    Cuda(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(err) => write!(f, "I/O error: {err}"),
            Self::InvalidDimensions { width, height } => {
                write!(f, "invalid image dimensions: {width}x{height}")
            }
            Self::InvalidChannelCount(n) => write!(f, "invalid channel count: {n}"),
            Self::OutOfBounds {
                x,
                y,
                width,
                height,
            } => write!(
                f,
                "coordinate ({x}, {y}) is out of bounds for {width}x{height} image"
            ),
            Self::AllocationOverflow => write!(f, "pixel buffer size calculation overflowed"),
            Self::UnsupportedFormat(msg) => write!(f, "unsupported format: {msg}"),
            Self::CorruptImage(msg) => write!(f, "corrupt image data: {msg}"),
            Self::InvalidArgument(msg) => write!(f, "invalid argument: {msg}"),
            Self::OracleUnavailable(msg) => write!(f, "golden oracle unavailable: {msg}"),
            Self::OracleFailed { status, stderr } => {
                write!(f, "golden oracle failed (status {status:?}): {stderr}")
            }
            Self::ComparisonFailed(msg) => write!(f, "image comparison failed: {msg}"),
            Self::ResourceLimitExceeded {
                resource,
                requested,
                limit,
            } => write!(
                f,
                "resource limit exceeded for {resource}: requested {requested}, limit {limit}"
            ),
            Self::UnsupportedOption(msg) => write!(f, "unsupported option: {msg}"),
            Self::Cuda(msg) => write!(f, "CUDA error: {msg}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(value: io::Error) -> Self {
        Self::Io(value)
    }
}
