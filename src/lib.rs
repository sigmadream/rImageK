//! ImageMagick 7의 핵심 데이터 구조, 코덱, 기하 변환 파이프라인을 Rust로 구현한 라이브러리입니다.
//!
//! CPU 멀티스레딩(`rayon`), AVX2/SSE2 SIMD, 그리고 선택적 CUDA GPU 가속(`--features cuda`)을 지원합니다.

/// 바이트 버퍼(`Blob`) 입출력 및 매직 바이트 기반 이미지 포맷 감지 모듈입니다.
pub mod blob;
/// 이미지 픽셀 버퍼 관리 및 가상 픽셀(virtual pixel) 조회 뷰 모듈입니다.
pub mod cache;
/// JPEG, PNM, Ultra HDR 이미지 인코더 및 디코더 모듈입니다.
pub mod coders;
/// RGB, YCbCr, CMYK 등 색공간 변환 모듈입니다.
pub mod colorspace;
/// NVIDIA CUDA GPU 가속 백엔드 모듈입니다(`cuda` 기능 활성화 시 포함).
#[cfg(feature = "cuda")]
pub mod cuda;
/// 아핀 변환, 전단, 임의 각도 회전, 투시 왜곡 등 기하 왜곡 파이프라인 모듈입니다.
pub mod distort;
/// 라이브러리 공통 에러 타입 및 `Result` 별칭 모듈입니다.
pub mod error;
/// EXIF 메타데이터 파싱, 생성 및 방향 태그 동기화 모듈입니다.
pub mod exif;
/// ImageMagick 스타일 기하 문자열(`"320x240^"`, `"+10+20"` 등) 파서 모듈입니다.
pub mod geometry;
/// 핵심 `Image` 데이터 모델, 색상 공간, 메타데이터 및 이미지 리스트 모듈입니다.
pub mod image;
/// 원시 픽셀 배열 가져오기(`import`) 및 내보내기(`export`) 모듈입니다.
pub mod pixel_io;
/// 내부 HDRI 픽셀 샘플 타입(`Quantum = f32`, Q16 범위) 및 스케일링 변환 모듈입니다.
pub mod quantum;
/// 23종 필터 기반 리사이즈, 썸네일, 리샘플링 파이프라인 모듈입니다.
pub mod resize;
/// 과도한 해상도 및 메모리 할당을 사전에 차단하는 리소스 제한 모듈입니다.
pub mod resource;
/// x86_64 AVX2/SSE2 기반 SIMD 가속 연산 및 스칼라 폴백 모듈입니다.
pub mod simd;
/// 픽셀 비교, 합성 테스트 이미지 생성, 원본 `magick` 비교용 테스트 유틸리티 모듈입니다.
pub mod testing;
/// 크롭, 반전, 90도 단위 무손실 회전, 여백 확장, 트림 등 기하 변환 모듈입니다.
pub mod transform;
/// 이미지 경계 바깥 좌표를 처리하는 가상 픽셀(virtual pixel) 정책 모듈입니다.
pub mod virtual_pixel;

pub use blob::{Blob, ImageFormat, detect_format};
pub use cache::{CacheView, CacheViewMut, PixelCache};
pub use colorspace::{
    cmyk_to_rgb, jpeg_ycbcr_to_rgb_fixed, rgb_slice_to_ycbcr, rgb_slice_to_ycbcr_single,
    rgb_to_ycbcr, ycbcr_slice_to_rgb, ycbcr_slice_to_rgb_single, ycbcr_to_rgb,
};
pub use distort::{
    DistortMethod, affine_transform_image, deskew_image, distort_image, distort_resize_image,
    rotate_image, shear_image, shear_rotate_image,
};
pub use error::{Error, Result};
pub use geometry::{
    AffineMatrix, GeometryFlags, GeometryInfo, GravityType, OffsetInfo, RectangleInfo,
    gravity_adjust_geometry, parse_affine_geometry, parse_geometry, parse_gravity_geometry,
    parse_meta_geometry, parse_page_geometry, parse_region_geometry,
};
pub use image::{
    AlphaTrait, ChannelMask, Colorspace, Image, ImageList, Orientation, PixelTrait, Rectangle,
    Resolution, ResolutionUnit,
};
pub use pixel_io::{StorageType, export_image_pixels, import_image_pixels};
pub use quantum::{QUANTUM_DEPTH, QUANTUM_MAX_U16, QUANTUM_RANGE, QUANTUM_RANGE_F64, Quantum};
pub use resize::{
    FilterType, ResizeFilter, acquire_resize_filter, default_filter_for, evaluate_filter,
    interpolative_resize_image, magnify_image, minify_image, resample_image, resize_image,
    resize_image_geometry, sample_image, sample_image_geometry, scale_image, scale_image_geometry,
    thumbnail_image,
};
pub use resource::ResourceLimits;
pub use transform::{
    auto_orient_image, chop_image, crop_image, crop_image_to_tiles, excerpt_image, extent_image,
    flip_image, flop_image, integral_rotate_image, roll_image, roll_image_geometry, shave_image,
    splice_image, transpose_image, transverse_image, trim_image,
};
pub use virtual_pixel::VirtualPixelMethod;
