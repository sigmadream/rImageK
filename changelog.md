# Changelog

## [Unreleased]

### Added

- CUDA GPU 가속 백엔드 추가 (`--features cuda`, `cudarc` 기반 NVRTC 커널 컴파일, `src/cuda/mod.rs`, `src/cuda/kernels.cu`)
  - GPU 기반 리사이즈(`resize_horizontal`, `resize_vertical`), 역매핑 왜곡(`inverse_map_bilinear`), 전단/회전(`x_shear`, `y_shear`) 커널 구현
  - CPU 대비 정합성 테스트(`tests/cuda.rs`) 및 4K 이미지 기준 CPU vs CUDA Criterion 벤치마크(`cuda_vs_cpu_4k`) 추가
- 사용자 체험용 예제 바이너리 추가 (`examples/beta_showcase.rs`, `examples/geometry_cli.rs`)

### Planned (향후 확장 범위)

- 추가 이미지 포맷 코더: PNG, WebP, 다중 프레임 GIF(지연 시간 및 dispose method 합성)
- 색공간 합성 및 보정 필터: Porter-Duff 합성(`Over`, `Copy`, `Multiply`, `Screen`, `DstIn`), Gaussian Blur, Sharpen/Unsharp Mask, Brightness/Contrast
- 프로파일 및 CLI 확장: ICC 프로파일 색공간 변환(`-profile`), 괄호 스택(`( ... )`) 서브 파이프라인, 드로잉 도형 렌더링, 수식 엔진(`fx`)

---

## [0.1.0] - 2026-12-20

### M5. Ultra HDR(UHDR) 확장

- `jpeg:detect-uhdr` 감지 및 `jpeg:hdrgm` 아티팩트 표식 구현, IPTC 및 주석 보존 검증
- `cli-uhdr.tap` 기반 `hdrgm` 메타데이터 파싱(공백 허용, 잘못된 벡터/스칼라 거부, 로케일 독립 부동소수점 파싱) 구현
- UHDR 게인맵 인코더 및 디코더(`src/coders/uhdr.rs`, `tests/uhdr.rs`) 구현
  - `uhdr:gainmap-quality` 범위(1..=100) 검증 및 실패 시 기존 대상 파일 비파괴 보장
  - 그레이스케일 UHDR 인코딩·디코딩 왕복 및 `jpeg:hdrgm` 표식 보존 검증
  - 게인맵 순차 기하 재생(`crop` -> `rotate 90` -> `filter + resize`)과 직접 변환 간 Exact Match 검증

### M4. 전단·기하 왜곡, CLI 회귀 및 성능 최적화

- 전단(shear), 임의 각도 회전 및 왜곡 연산(`src/distort.rs`, `tests/distort_and_cli.rs`) 구현
  - `ShearImage`, Paeth 3-pass 기반 `ShearRotateImage`(직각 각도 빠른 경로 위임), `DeskewImage` 구현
  - `AffineTransformImage`, `DistortImage`(`AffineProjection`, `Affine`, `ScaleRotateTranslate`, `Perspective`, `PerspectiveProjection`, `BilinearForward`, `BilinearReverse`), `DistortResizeImage`, `RotateImage` 구현
  - `validate.h` 기하/변환 `convert_options` 오라클 차분 테스트, 순차 파이프라인 순서 민감성 검증, JPEG-기하변환-EXIF 동기화 엔드투엔드(end-to-end) 통합 테스트 구축
- 병렬화, SIMD 벡터화 및 벤치마크(`src/simd.rs`, `tests/determinism.rs`, `benches/pipeline.rs`) 구현
  - Rayon 기반 스캔라인 병렬화 적용(Resize, Scale, Flip/Flop, Rotate, Affine/Distort, YCbCr 색공간 변환)
  - 단일 스레드와 멀티스레드 실행 결과 간 비트 단위 100% 결정성(determinism) 속성 테스트 구축
  - x86_64 AVX2/SSE2 SIMD 벡터화 및 스칼라 폴백 적용(리사이즈 컨볼루션 누산, RGB <-> YCbCr 변환, Quantum <-> u8 변환)
  - Criterion 벤치마크 스위트 구성(JPEG 인코딩/디코딩, `rose.pnm` 및 4K Lanczos 리사이즈, 90/45도 회전, 원본 `magick` CLI 비교)

### M3. 고정밀 리사이즈 엔진 및 JPEG 고급·보안·EXIF 통합

- 리사이즈 및 리샘플링 엔진(`src/resize.rs`, `tests/resize.rs`) 구현
  - 비컨볼루션 리사이즈(`SampleImage`, `ScaleImage`, `MagnifyImage`, `MinifyImage`) 구현
  - 1D 리사이즈 필터 23종(`Point`, `Box`, `Triangle`, `Hermite`, `Cubic`, `Catrom`, `Mitchell`, `Lanczos`, `Lanczos2`, `Gaussian`, `LanczosSharp`, `Lanczos2Sharp`, `LanczosRadius`, `Robidoux`, `RobidouxSharp`, `Spline`, `Lagrange`, `Kaiser`, `Sinc`, `SincFast`, `Jinc`, `MagicKernelSharp2013`, `MagicKernelSharp2021`) 및 기본 필터 자동 선택 규칙 구현
  - 2-pass 분리형 컨볼루션 엔진(`HorizontalFilter`/`VerticalFilter` 순서 최적화, 알파 프리멀티플라이(premultiplied alpha) 누적, 채널 특성·채널 마스크·쓰기 마스크 분기) 구현
  - `ResampleImage`, `ThumbnailImage`, `InterpolativeResizeImage` 구현
  - `resize-filter-pixels.q16.txt` 12종 Lanczos Q16 정밀 픽셀 회귀 테스트 통과(필터 채널 <= 1 Quantum, 복사/마스크 보호 채널 Exact Match)
- JPEG 세부 옵션, 메타데이터 및 보안 방어(`src/coders/jpeg/`, `src/exif.rs`, `src/resource.rs`, `fuzz/`) 구현
  - `-quality`, 점진적 JPEG(`PJPEG`), 크로마 서브샘플링(`jpeg:sampling-factor`), 허프만 최적화, 재시작 마커, DCT 방식, 디코딩 옵션(`fancy-upsampling`, `block-smoothing`, `jpeg:size`), 목표 용량 이진 탐색(`jpeg:extent`), 미지원 옵션(`q-table`, `arithmetic-coding`) 명시적 에러 정책 구현
  - 마커 세그먼트(`APP0` JFIF, `APP1` EXIF/XMP, `APP2` 멀티청크 ICC, `APP13` IPTC/8BIM, `COM`) 파서/라이터 및 `-strip`/`profile:skip` 구현
  - `cli-exif.tap` 시나리오 이식(리틀/빅 엔디안 EXIF 치수 자동 동기화, `IFD1` 썸네일 보존, 폭 65536 이상 `SHORT` -> `LONG` 승격, Orientation 1~8 연동, 손상 프로파일 방어)
  - 손상된 JPEG 입력 방어, `SOF` 단계 Image Bomb 사전 차단(`max_width`, `max_height`, `max_memory`), 원자적 쓰기 기반 기존 파일 보존, `cargo-fuzz` 기반 `jpeg_decode` 퍼징 하네스 구성

### M2. 지오메트리 파서 및 무손실 기하 변환

- 기하학 파서 및 기준점 계산(`src/geometry.rs`, `tests/geometry.rs`) 구현
  - `GeometryFlags`, `GeometryInfo`, `RectangleInfo`, `OffsetInfo`, `AffineMatrix` 정의
  - `ParseGeometry`, `ParseMetaGeometry`, `ParsePageGeometry`, `ParseRegionGeometry`, `ParseAffineGeometry` 및 리사이즈 수식자(`!`, `^`, `>`, `<`, `%`, `@`, `~`, `#`) 구현
  - 9방향 `GravityType` 및 `GravityAdjustGeometry`/`ParseGravityGeometry` 구현
- 무손실 기하 변환(`src/transform.rs`, `tests/transform.rs`) 구현(전 항목 Exact Match 검증)
  - `FlipImage`, `FlopImage`, `TransposeImage`, `TransverseImage`, `IntegralRotateImage`(0/90/180/270도), `AutoOrientImage`(EXIF Orientation 1~8)
  - `CropImage`, `CropImageToTiles`, `ExcerptImage`, `ExtentImage`, `ChopImage`, `SpliceImage`, `ShaveImage`, `RollImage`, `TrimImage`

### M1. 공통 코어, TDD 검증 하네스 및 기본 JPEG I/O

- 핵심 데이터 모델 및 픽셀 캐시(`src/quantum.rs`, `src/image.rs`, `src/cache.rs`, `src/virtual_pixel.rs`, `src/blob.rs`, `src/pixel_io.rs`) 구현
  - f32 HDRI 및 Q16 u16 변환 `Quantum` 타입, `Image` 구조체, 스캔라인 기반 `PixelCache`/`CacheView`, `VirtualPixelMethod`, `Blob` I/O 및 매직 바이트 포맷 감지기, 무손실 `PNM`/`PPM` 코더(`rose.pnm` Exact Match) 구현
- 검증 원칙 및 골든 오라클(golden oracle) 테스트 하네스(`src/testing.rs`, `tests/harness_and_oracle.rs`) 구축
  - 원본 `magick` 바이너리 기반 차분 테스트(differential testing) 및 3단계 허용 오차 계약(tolerance contract) 적용
    - Exact Match: 오차 0(PNM 왕복, 지오메트리 파서, 무손실 변환, 리사이즈 복사/마스크 보호 채널)
    - Bounded Pixel Diff: Max Abs Error <= 1 Quantum(Q16) 또는 1e-4(f32)(Resize 필터링 채널, Resample, Scale, 알파 프리멀티플라이 보정, JPEG-YCbCr 변환)
    - Metric Threshold: 정규화 RMSE <= 0.004 또는 지정 PSNR/SSIM(JPEG/PJPEG 손실 왕복, ShearRotate, Shear, Affine/Perspective Distort)
  - 테스트 피라미드(L1 단위, L2 불변식/속성, L3 골든 오라클, L4 보안/퍼징) 및 `assert_images_exact`, `assert_images_near`, `run_oracle_magick`, 합성 픽스처 빌더, `resize-filter-pixels.q16.txt` 파서, `ValidateImportExportPixels` 구축
- 기본 JPEG 코더 및 색공간 정합성(`src/coders/jpeg/`, `src/colorspace.rs`, `tests/jpeg.rs`) 구현
  - `IsJPEG` 시그니처 판별, `JPEG`/`JPG`/`PJPEG` 별칭 등록, `PingImage`/`PingBlob`, `zune-jpeg` 디코더 및 `jpeg-encoder` 인코더 연동
  - `ValidateRGBToJPEGYCbCr`/`ValidateJPEGYCbCrToRGB` 기준 벡터 통과, `JCS_GRAYSCALE`/`RGB`/`YCbCr`/`CMYK`/`YCCK`(Adobe APP14 반전 포함) 처리 및 메모리·디스크 왕복 RMSE <= 0.004 검증
