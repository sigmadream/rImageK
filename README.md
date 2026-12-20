# rimagemagick

> "Rust 스터디"를 진행하였습니다. 해당 스터디를 진행하면서 만들어본 실험용 패키지입니다. 해당 패키지는 ImageMagick의 핵심 기능과 API를 Rust로 옮겨 구현하고, CPU 병렬 처리와 CUDA GPU 가속을 실험하기 위해 만든 학습용 라이브러리 입니다. 실무 서비스 배포보다는 CUDA와 병렬 프로그래밍 원리를 직접 익히고 검증하는 데 목적이 있습니다. 그리고 코드에 잡다하고 과도한 주석이 달려있는 이유는 제가 Rust에 익숙하지 않아서 그런 것으로 향후에 Rust를 좀 더 학습해서 차분하게 개선해 나가도록 하겠습니다.

`rimagemagick`은 대표적인 이미지 처리 도구인 ImageMagick 7의 핵심 데이터 구조, 이미지 포맷 인코더/디코더(JPEG, PNM, Ultra HDR), 기하학 문자열 파서 및 이미지 변환 파이프라인을 Rust로 다시 구현한 프로젝트입니다. 여기에 CPU 병렬 처리(`rayon`, AVX2/SSE2 SIMD)와 NVIDIA CUDA GPU 가속을 적용하여 성능과 동작 원리를 실험했습니다.

단순히 비슷한 기능만 흉내 내는 데 그치지 않고, 원본 `magick` 실행 파일이 만든 결과 이미지를 정답지(golden oracle)로 삼아 픽셀 단위로 비교하는 테스트를 작성했습니다. 또한 싱글스레드 실행 결과와 멀티스레드 실행 결과가 매번 똑같이 나오는지도 함께 검증했습니다.

## 요약

- Rust 2024 에디션 기반 이미지 처리 라이브러리 크레이트
- PNM(PBM/PGM/PPM), JPEG(서브샘플링, EXIF 지원), Ultra HDR(UHDR) 인코딩/디코딩
- ImageMagick 문자열 파서, 무손실 변환(회전, 반전 등) 및 기하 왜곡
- CPU 스캔라인(scanline) 멀티스레딩(`rayon`), CUDA GPU(`cudarc` + NVRTC)
- 원본 `magick`과 픽셀 단위 결과 비교, 싱글스레드/멀티스레드 동일성 테스트

## Rust를 활용해서 얻은 장점과 단점

### 장점

1. 언어 차원에서 메모리 안전성과 기본적인 보안 방어를 확보할 수 있었습니다. C/C++ 기반 이미지 처리 라이브러리에서 자주 발생하는 버퍼 오버플로(buffer overflow)나 이미 해제된 메모리에 다시 접근하는 버그(use-after-free)를 Rust의 소유권(ownership) 규칙과 배열 범위 검사로 미리 막을 수 있었습니다. 또한 이미지 크기 정보를 비정상적으로 크게 조작한 파일(Image Bomb)이 들어오더라도 `ResourceLimits`의 오버플로 검사 곱셈(`checked_mul`)을 통해 헤더를 읽는 단계에서 과도한 메모리 할당을 사전에 차단했습니다.

2. 데이터 경합 없이 CPU 멀티스레딩을 간결하게 구현할 수 있었습니다. `rayon` 라이브러리를 사용해 이미지의 각 가로줄(scanline)을 여러 CPU 코어에 나누어 처리하도록 리사이즈, 회전, 왜곡, 색공간 변환 전반에 적용했습니다. 여러 스레드가 같은 메모리에 동시에 접근하며 생기는 데이터 경합(data race)을 컴파일 시점에 막을 수 있었고, 싱글스레드와 멀티스레드 실행 결과가 비트 단위까지 완전히 같은지도 수월하게 검증했습니다.

3. 성능 최적화와 안전한 에러 및 상태 관리가 함께 가능했습니다. `src/simd.rs`에서 현재 CPU가 AVX2나 SSE2 명령어를 지원하는지 실행 시점에 확인(`is_x86_feature_detected!`)하고, 한 번에 여러 픽셀을 처리하는 SIMD 명령어(intrinsics)를 안전하게 감싸서 사용했습니다. 또한 열거형(`FilterType`, `DistortMethod`, `Error`)과 `Result` 타입 덕분에 예외 처리나 `match` 분기 누락을 컴파일 단계에서 빠짐없이 잡아낼 수 있었습니다.

4. 빌드, 테스트, 벤치마크를 `cargo` 하나의 도구로 통합 관리할 수 있었습니다. `cargo test`로 전체 테스트를 실행하고, CUDA 가속이 필요할 때만 선택 옵션(`--features cuda`)을 켜는 방식으로 깔끔하게 개발 환경을 운영할 수 있었습니다.

### 단점

1. CUDA GPU 커널을 직접 작성하고 연동하는 데 구조적인 번거로움이 있었습니다. 순수 Rust 코드만으로 실용적인 CUDA GPU 커널을 작성하기에는 아직 생태계 지원이 부족하여, 별도의 CUDA C 소스(`src/cuda/kernels.cu`)를 `include_str!`로 불러온 뒤 `cudarc`와 NVRTC로 프로그램 실행 시점에 컴파일하는 방식을 선택했습니다. 이 과정에서 GPU 커널에 넘기는 인자 순서와 버퍼 타입이 일치하는지 컴파일러가 자동으로 검사해 주지 못하기 때문에, `unsafe` 블록 안에서 개발자가 직접 맞춰야 하는 복잡함이 있었습니다.

2. 기존 C 참고 코드를 Rust로 옮길 때 초기 구현 시간이 더 걸렸습니다. 원본 ImageMagick의 C 코드는 암묵적인 형 변환과 포인터 연산을 자유롭게 사용하는 반면, Rust에서는 타입 변환을 일일이 명시해야 하고 `f32`와 `f64` 사이의 정밀도 경계를 관리하며 가변 버퍼를 여러 스레드가 안전하게 나눠 쓰도록 설계해야 하므로 초기 작성 속도가 다소 느려졌습니다.

3. 컴파일 시간이 길어지고 외부 포맷을 모두 구현하기에는 범위가 방대했습니다. `rayon`, `cudarc`, `criterion` 등 외부 라이브러리가 늘어날수록 최적화를 포함한 릴리스 빌드 시간이 길어지는 단점이 있습니다. 

## CUDA 활용의 의의

1. CPU 준비 단계와 GPU 반복 연산 단계를 분리한 구조를 검증했습니다. 필터 가중치 표 생성(`AxisTable`), 역매핑 좌표 계수 계산(`InverseMap`), 회전 계획 수립(`RotatePlan`)처럼 계산량은 적지만 조건 분기가 많은 로직은 기존 Rust CPU 코드를 그대로 재사용했습니다. 대신 수백만 개의 픽셀을 똑같이 반복 계산하는 작업(`resize_horizontal`, `resize_vertical`, `inverse_map_bilinear`, `x_shear`, `y_shear`)만 GPU 커널에 맡겨 코드 중복을 줄이면서 CPU 버전과 동일한 함수 인터페이스를 유지했습니다.

2. GPU 연산에서도 CPU 기준 코드와 같은 수준의 정확도를 유지하는 방법을 확인했습니다. GPU는 기본적으로 곱셈과 덧셈을 하나로 합쳐 계산하는 FMA(fused multiply-add) 최적화를 사용하는데, 이 때문에 CPU 결과와 미세한 오차가 생길 수 있습니다. NVRTC 컴파일 옵션으로 이를 끄고(`fmad: Some(false)`), 이미지 바깥 픽셀 처리 규칙(virtual pixel)과 투명도(premultiplied alpha) 누적 공식을 CPU와 똑같이 적용함으로써 모든 CUDA 커널이 CPU 결과 대비 1 Quantum(또는 1e-4) 이내의 오차 기준(`tests/cuda.rs`)을 통과하도록 구현했습니다.

3. GPU 가속이 실제로 빨라지는 조건과 병목 원인을 측정 데이터로 파악했습니다. 단순히 연산을 GPU로 옮긴다고 무조건 빨라지는 것이 아니라, 픽셀당 계산량(연산 밀도(arithmetic intensity)), 메인 메모리(RAM)와 GPU 메모리(VRAM) 사이에서 PCIe 버스로 데이터를 복사하는 시간(`HtoD`/`DtoH`), 그리고 일반 소비자용 GPU의 64비트 실수(`f64`) 연산 성능 한계가 실제 처리 시간에 어떤 영향을 미치는지 직접 측정하고 분석한 데 이번 프로젝트의 핵심 의의가 있습니다.

## 벤치마크 결과

### 측정 환경

- CPU: AMD Ryzen 7 8845HS (16 논리 프로세서, AVX2/SSE2 지원)
- GPU: NVIDIA GeForce RTX 4060 Laptop GPU (VRAM 8188 MiB, 드라이버 621.01)
- 측정 도구: Criterion 0.5 (`cargo bench --features cuda --bench pipeline`, 20 samples 기준)

### 4K 이미지 기준 CPU 대비 CUDA 성능 비교 (`cuda_vs_cpu_4k`)

테스트용으로 생성한 4K 해상도(`3840x2160`, sRGB `f32`, 이미지당 약 99.5 MB) 이미지를 대상으로, CPU(Rayon 16스레드 + SIMD)와 CUDA(메인 메모리에서 GPU로 데이터 복사(`HtoD`), GPU 커널 실행, 결과를 다시 메인 메모리로 복사(`DtoH`)하는 전체 시간 포함)의 처리 시간을 비교한 결과입니다.

| 연산 항목 | CPU 평균 시간 | CUDA 평균 시간 | 상대 속도 (CPU / CUDA) | 비고 |
| :--- | :---: | :---: | :---: | :--- |
| Lanczos 리사이즈 (`3840x2160` -> `1920x1080`) | 97.76 ms | 54.05 ms | 1.81배 | GPU 가속 효과 확인 |
| 15도 전단 회전 (`shear_rotate_image`, 3-pass) | 213.48 ms | 227.27 ms | 0.94배 | 메모리 전송 및 FP64 병목 |
| 투시 왜곡 (`distort_image`, Perspective) | 102.61 ms | 113.48 ms | 0.90배 | 메모리 전송 및 FP64 병목 |

### CPU 파이프라인 및 ImageMagick CLI 참고 측정 결과

기본 샘플(`tests/rose.pnm`, `70x46`) 및 4K 테스트 이미지를 대상으로 측정한 CPU 파이프라인 벤치마크 결과입니다.

| 벤치마크 항목 | 평균 시간 | 중앙값 | 비고 |
| :--- | :---: | :---: | :--- |
| `jpeg/decode_rose_q90` | 0.0336 ms | 0.0324 ms | `zune-jpeg` 디코딩 |
| `jpeg/encode_rose_q90` | 0.1573 ms | 0.1244 ms | `jpeg-encoder` 인코딩 (Q90) |
| `resize_lanczos/rose_to_140x92` | 0.2932 ms | 0.2895 ms | 소형 이미지 2배 확대 |
| `resize_lanczos/4k_to_1920x1080` | 93.0743 ms | 92.4309 ms | 4K -> 1080p 축소 (CPU) |
| `rotate/rose_90deg` | 0.0376 ms | 0.0354 ms | 무손실 직각 회전 |
| `rotate/rose_45deg` | 0.2994 ms | 0.2892 ms | Paeth 3-pass 임의 각도 회전 |
| `compare_magick/rimagemagick_rose_resize_140x92` | 0.4517 ms | 0.3829 ms | 메모리 내 라이브러리 함수 직접 호출 |
| `compare_magick/magick_cli_rose_resize_140x92` | 97.2713 ms | 90.1129 ms | 외부 프로세스 실행 및 파일 I/O 포함 |

### 벤치마크 분석

1. 4K Lanczos 리사이즈에서 CUDA가 약 1.81배 빠르게 측정된 이유는 주변 여러 픽셀에 가중치를 곱해 더하는 1차원 필터 연산(multi-tap 1D convolution)을 32비트 실수(`f32`)로 수행하여 GPU의 병렬 연산 효율이 높았고, 출력 크기가 1080p로 줄어들면서 GPU에서 CPU로 되돌려 보내는 데이터 양(`DtoH`, 약 24.9 MB)도 크게 감소했기 때문입니다.

2. 15도 전단 회전과 투시 왜곡에서 CUDA가 CPU보다 약 6.5%~10.6% 느리게 측정된 이유는 함수를 한 번 호출할 때마다 약 99.5 MB의 원본 이미지를 GPU로 보내고(`HtoD`), 결과를 다시 받아오며(`DtoH`), 중간 작업용 VRAM을 할당하는 비용이 매번 발생하기 때문입니다. 더불어 두 커널이 CPU와 같은 정확도를 맞추기 위해 좌표 계산과 보간에 64비트 실수(`double`, FP64)를 사용했는데, 일반 소비자용 GPU(RTX 4060)는 FP64 연산 성능이 크게 제한되어 있어 이 점도 주요 원인으로 작용했습니다.

3. ImageMagick CLI 비교 결과는 `rimagemagick`이 이미 메모리에 올라온 이미지에 대해 라이브러리 함수를 바로 호출하는 시간을 측정하는 반면, `magick`은 매 반복마다 새 프로세스를 실행하고 디스크에서 파일을 읽고 쓰는 시간까지 포함합니다. 따라서 순수한 연산 속도 비교보다는 외부 프로그램을 호출할 때와 라이브러리를 코드에 직접 포함해 호출할 때의 실행 비용 차이로 해석하는 것이 맞습니다.

## 결론

1. `rimagemagick` 프로젝트는 Rust의 메모리 안전성과 `rayon`와 SIMD 기반의 안정적인 CPU 병렬 처리를 결합하여, ImageMagick 7의 핵심 기능과 기하 변환 파이프라인을 높은 정확도로 재구현할 수 있음을 확인했습니다.

2. CUDA 백엔드 실험을 통해 계산량이 많은 고해상도 축소(4K Lanczos 리사이즈)에서는 PCIe 데이터 복사 비용을 포함하고도 약 1.81배의 실질적인 가속 효과를 얻었습니다. 반대로 메모리 복사 비중이 크거나 64비트 실수(`f64`) 의존도가 높은 단일 기하 연산에서는 CPU-GPU 간 왕복 전송 비용과 FP64 성능 제약이 병목으로 작용한다는 점을 수치로 확인했습니다.

3. 향후 여러 이미지 처리 단계를 연속으로 실행할 때 중간 결과를 매번 CPU로 내리지 않고 GPU 메모리에 유지한 채 이어서 처리하는 파이프라인 체이닝(pipeline chaining), 전송 속도를 높이는 고정 메모리(pinned memory) 기반 비동기 스트림 전송, 그리고 허용 오차 범위 안에서의 32비트 실수(FP32) 최적화를 도입한다면 회전과 왜곡 같은 메모리 집약적 연산에서도 CUDA 병렬 처리의 성능을 한층 더 끌어올릴 수 있을 것입니다.

---

## 컴파일 (Build)

### 기본 빌드

```bash
# 디버그 빌드
cargo build

# 릴리스 빌드 (최적화 포함)
cargo build --release

# CUDA 가속 기능 포함 빌드 (NVIDIA GPU + CUDA Toolkit 필요)
cargo build --release --features cuda
```

### 빠른 문법, 타입 검사 및 문서 생성

```bash
# 바이너리 생성 없이 컴파일 가능 여부만 빠르게 검사
cargo check

# API 문서 생성 (target/doc/rimagemagick/index.html)
cargo doc --no-deps
```

### 정적 분석 (Clippy)

```bash
cargo clippy --all-targets
```

## 테스트 (Test)

### 전체 테스트 실행

```bash
cargo test
```

### 단위 테스트 (Library Unit Tests)

`src/` 내부의 모듈 단위 테스트(23개)만 실행합니다.

```bash
# 전체 라이브러리 단위 테스트
cargo test --lib

# 특정 모듈 단위 테스트 필터링 예시
cargo test --lib quantum
cargo test --lib colorspace
cargo test --lib resource
cargo test --lib exif
cargo test --lib coders::jpeg
```

### 통합 테스트 (Integration Tests)

`tests/` 디렉터리에는 8개의 통합 테스트 스위트가 있습니다.

```bash
# Blob I/O 및 PNM 코더 테스트 (4개)
cargo test --test blob_and_pnm

# Quantum, Image, PixelCache, VirtualPixel 코어 테스트 (4개)
cargo test --test core_and_cache

# 검증 하네스 및 골든 오라클 테스트 (6개)
cargo test --test harness_and_oracle

# JPEG 코더, 메타데이터/EXIF/UHDR 및 오라클 차등 테스트 (7개)
cargo test --test jpeg

# 지오메트리 문자열 파서 및 수식자 테스트 (4개)
cargo test --test geometry

# 무손실 변환(Crop, Flip/Flop, 90/180/270 회전, AutoOrient, Extent, Trim 등) 테스트 (4개)
cargo test --test transform

# 고정밀 리사이즈(23종 필터, Sample/Scale/Resample/Thumbnail) 테스트 (3개)
cargo test --test resize

# 전단, 임의 각도 회전, Deskew, 아핀/투시 왜곡 및 CLI 파이프라인 회귀 테스트 (3개)
cargo test --test distort_and_cli

# CUDA GPU 연산 vs CPU 기준 결과 비교 테스트 (5개, --features cuda 필요)
cargo test --release --features cuda --test cuda

# 4K 기준 CPU vs CUDA 성능 벤치마크
cargo bench --features cuda --bench pipeline -- cuda_vs_cpu_4k
```

#### 골든 오라클(`magick`) 테스트 환경 변수

- `tests/harness_and_oracle.rs`의 `golden_oracle_magick_bridge_matches_rose_pnm` 테스트는 시스템의 `magick` 실행 파일을 필수로 요구합니다.
- `tests/jpeg.rs`의 `jpeg_oracle_differential_check_when_magick_available` 테스트는 `magick` 실행 파일이 탐지될 때만 오라클 비교를 수행합니다.
- 기본 `PATH` 외의 경로에 있는 바이너리를 사용하려면 `MAGICK_BIN`을 지정하세요.

```bash
MAGICK_BIN=/usr/bin/magick cargo test --test harness_and_oracle
```

### 퍼징 테스트 (Fuzzing)

`fuzz/` 디렉터리에 `cargo-fuzz`(`libfuzzer-sys`) 기반의 독립 워크스페이스(`rimagemagick-fuzz`)가 구성되어 있습니다.

- 타깃: `jpeg_decode` (`fuzz/fuzz_targets/jpeg_decode.rs`)
- 시드 코퍼스: `fuzz/corpus/jpeg_decode/`

```bash
# nightly 툴체인 및 cargo-fuzz 필요 (cargo install cargo-fuzz)
cd fuzz
cargo +nightly fuzz run jpeg_decode
```

## 사용자 테스트 및 활용 가이드

> 현재 베타 버전에서 지원하는 입출력 포맷은 JPEG(`.jpg`, `.jpeg`)과 PNM(`.pnm`, `.ppm`, `.pgm`, `.pbm`)입니다.

### 원클릭 10종 기하 연산 쇼케이스 (`beta_showcase`)

샘플 이미지(`tests/rose.pnm`) 또는 사용자 본인의 이미지를 입력으로 받아 10가지 대표적인 기하 연산 파이프라인을 일괄 실행하고, 결과 이미지와 처리 시간을 출력합니다.

```bash
# 기본 샘플(tests/rose.pnm)로 실행 -> target/beta-showcase/ 에 결과 저장
cargo run --release --example beta_showcase

# 사용자 이미지(JPEG/PNM)로 직접 실행
cargo run --release --example beta_showcase -- path/to/your_photo.jpg target/my-beta-test
```

| 번호 | 케이스 | 적용 API / 수식 | 확인 가능한 동작 |
| :--- | :--- | :--- | :--- |
| 01 | EXIF 자동 정위치 | `auto_orient_image` | EXIF Orientation 태그 기준 정방향 정규화 |
| 02 | 종횡비 유지 리사이즈 | `resize_image_geometry(..., "320x240", FilterType::Lanczos, 1.0)` | 상자 내 최대 맞춤(fit) + Lanczos 필터링 |
| 03 | 커버 채우기 + 중앙 크롭 | `"200x200^"` + `crop_image(..., "200x200", GravityType::Center)` | 프로필/카드용 정사각형 썸네일 생성 |
| 04 | 고속 썸네일 | `thumbnail_image(..., 128, 128)` | 빠른 축소 썸네일 생성 |
| 05 | 무손실 90도 회전 + 좌우 반전 | `integral_rotate_image(90)` + `flop_image` | 보간 없는 픽셀 재배치(Exact Match) |
| 06 | 캔버스 여백(프레임) 확장 | `extent_image(..., GravityType::Center)` | 지정 배경색으로 캔버스 중앙 배치 및 여백 추가 |
| 07 | 타일 분할 (2x2) | `crop_image_to_tiles(..., "50%x50%")` | 이미지를 4개 타일로 균등 분할 저장 |
| 08 | 임의 각도 회전 (+15°) | `rotate_image(..., 15.0)` | 배경색 채우기가 포함된 임의 각도 회전 |
| 09 | 전단(Shear) 후 자동 기울기 보정 | `shear_image` → `deskew_image` | 기울어진 이미지의 자동 수평 보정 |
| 10 | 투시 왜곡 (Keystone) | `distort_image(..., DistortMethod::Perspective, ...)` | 4점 제어점 기반 원근(키스톤) 변형 |

### 대화형 이미지 기하 연산 CLI (`geometry_cli`)

특정 연산만 골라 내 이미지에 바로 적용해보고 싶을 때 사용합니다.

```bash
# 전체 명령어 및 옵션 도움말 확인
cargo run --example geometry_cli -- --help

# 이미지 메타데이터(크기, 색공간, 채널, Orientation, 프로파일) 확인
cargo run --release --example geometry_cli -- info tests/rose.pnm

# 리사이즈 (Lanczos / Mitchell / Catrom / Triangle / Box / Point / Cubic)
cargo run --release --example geometry_cli -- resize input.jpg out_fit.jpg 800x600 lanczos
cargo run --release --example geometry_cli -- resize input.jpg out_pct.jpg 50%

# 썸네일 / 무손실 크롭 / 캔버스 확장
cargo run --release --example geometry_cli -- thumbnail input.jpg out_thumb.jpg 256
cargo run --release --example geometry_cli -- crop input.jpg out_crop.jpg 400x300+50+50
cargo run --release --example geometry_cli -- extent input.jpg out_pad.jpg 1000x1000 center

# 회전 / 반전 / EXIF 정위치 / 전단 / 기울기 보정 / 투시 왜곡 / 타일 분할
cargo run --release --example geometry_cli -- rotate input.jpg out_rot.jpg 25
cargo run --release --example geometry_cli -- flip input.jpg out_flip.jpg
cargo run --release --example geometry_cli -- flop input.jpg out_flop.jpg
cargo run --release --example geometry_cli -- auto-orient input.jpg out_oriented.jpg
cargo run --release --example geometry_cli -- shear input.jpg out_shear.jpg 8 0
cargo run --release --example geometry_cli -- deskew input.jpg out_deskew.jpg
cargo run --release --example geometry_cli -- perspective input.jpg out_persp.jpg 15
cargo run --release --example geometry_cli -- tiles input.jpg target/tiles 50%x50%
```
