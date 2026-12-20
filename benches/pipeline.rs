use std::process::Command;

use criterion::{Criterion, black_box, criterion_group, criterion_main};
use rimagemagick::blob::Blob;
use rimagemagick::coders::jpeg::{JpegReadOptions, JpegWriteOptions, read_jpeg, write_jpeg};
use rimagemagick::coders::pnm::read_pnm;
use rimagemagick::distort::shear_rotate_image;
use rimagemagick::image::Colorspace;
use rimagemagick::resize::{FilterType, resize_image};
use rimagemagick::testing::{
    find_magick_binary, imagemagick_tests_dir, make_resize_filter_pattern,
};
use rimagemagick::transform::integral_rotate_image;

fn load_rose() -> rimagemagick::Image {
    let rose_path = imagemagick_tests_dir().join("rose.pnm");
    let blob = Blob::from_file(&rose_path).expect("failed to load rose.pnm");
    read_pnm(blob.as_bytes()).expect("failed to decode rose.pnm")
}

fn bench_jpeg_codec(c: &mut Criterion) {
    let rose = load_rose();
    let write_opts = JpegWriteOptions {
        quality: Some(90),
        ..JpegWriteOptions::default()
    };
    let read_opts = JpegReadOptions::default();
    let encoded = write_jpeg(&rose, &write_opts).expect("jpeg encode failed");

    let mut group = c.benchmark_group("jpeg");
    group.bench_function("encode_rose_q90", |b| {
        b.iter(|| write_jpeg(black_box(&rose), black_box(&write_opts)).unwrap())
    });
    group.bench_function("decode_rose_q90", |b| {
        b.iter(|| read_jpeg(black_box(&encoded), black_box(&read_opts)).unwrap())
    });
    group.finish();
}

fn bench_resize(c: &mut Criterion) {
    let rose = load_rose();
    let img_4k = make_resize_filter_pattern(3840, 2160, Colorspace::SRgb, false)
        .expect("failed to build 4K synthetic fixture");

    let mut group = c.benchmark_group("resize_lanczos");
    group.sample_size(20);
    group.bench_function("rose_to_140x92", |b| {
        b.iter(|| resize_image(black_box(&rose), 140, 92, FilterType::Lanczos, 1.0).unwrap())
    });
    group.bench_function("4k_to_1920x1080", |b| {
        b.iter(|| resize_image(black_box(&img_4k), 1920, 1080, FilterType::Lanczos, 1.0).unwrap())
    });
    group.finish();
}

fn bench_rotate(c: &mut Criterion) {
    let rose = load_rose();
    let mut group = c.benchmark_group("rotate");
    group.bench_function("rose_90deg", |b| {
        b.iter(|| integral_rotate_image(black_box(&rose), 90).unwrap())
    });
    group.bench_function("rose_45deg", |b| {
        b.iter(|| shear_rotate_image(black_box(&rose), 45.0).unwrap())
    });
    group.finish();
}

fn bench_compare_magick(c: &mut Criterion) {
    let Some(magick_bin) = find_magick_binary() else {
        return;
    };
    let rose_path = imagemagick_tests_dir().join("rose.pnm");
    let rose = load_rose();

    let mut group = c.benchmark_group("compare_magick");
    group.sample_size(15);
    group.bench_function("rimagemagick_rose_resize_140x92", |b| {
        b.iter(|| resize_image(black_box(&rose), 140, 92, FilterType::Lanczos, 1.0).unwrap())
    });
    group.bench_function("magick_cli_rose_resize_140x92", |b| {
        b.iter(|| {
            let status = Command::new(&magick_bin)
                .arg(&rose_path)
                .args(["-filter", "Lanczos", "-resize", "140x92!", "null:"])
                .status()
                .expect("failed to execute magick");
            assert!(status.success());
        })
    });
    group.finish();
}

#[cfg(feature = "cuda")]
fn bench_cuda(c: &mut Criterion) {
    use rimagemagick::cuda;
    use rimagemagick::distort::{DistortMethod, distort_image};

    if !cuda::is_available() {
        return;
    }
    let img_4k = make_resize_filter_pattern(3840, 2160, Colorspace::SRgb, false)
        .expect("failed to build 4K synthetic fixture");
    // Warm up CUDA context and NVRTC compilation before timing.
    let _ = cuda::resize_image(&img_4k, 1920, 1080, FilterType::Lanczos, 1.0).unwrap();

    let mut group = c.benchmark_group("cuda_vs_cpu_4k");
    group.sample_size(20);
    group.bench_function("cpu_resize_4k_to_1080p_lanczos", |b| {
        b.iter(|| resize_image(black_box(&img_4k), 1920, 1080, FilterType::Lanczos, 1.0).unwrap())
    });
    group.bench_function("cuda_resize_4k_to_1080p_lanczos", |b| {
        b.iter(|| {
            cuda::resize_image(black_box(&img_4k), 1920, 1080, FilterType::Lanczos, 1.0).unwrap()
        })
    });
    group.bench_function("cpu_rotate_4k_15deg", |b| {
        b.iter(|| shear_rotate_image(black_box(&img_4k), 15.0).unwrap())
    });
    group.bench_function("cuda_rotate_4k_15deg", |b| {
        b.iter(|| cuda::shear_rotate_image(black_box(&img_4k), 15.0).unwrap())
    });

    let persp_args = [
        0.0, 0.0, 120.0, 80.0, 3839.0, 0.0, 3700.0, 110.0, 0.0, 2159.0, 60.0, 2080.0, 3839.0,
        2159.0, 3750.0, 2020.0,
    ];
    group.bench_function("cpu_distort_4k_perspective", |b| {
        b.iter(|| {
            distort_image(
                black_box(&img_4k),
                DistortMethod::Perspective,
                black_box(&persp_args),
                false,
            )
            .unwrap()
        })
    });
    group.bench_function("cuda_distort_4k_perspective", |b| {
        b.iter(|| {
            cuda::distort_image(
                black_box(&img_4k),
                DistortMethod::Perspective,
                black_box(&persp_args),
                false,
            )
            .unwrap()
        })
    });
    group.finish();
}

#[cfg(not(feature = "cuda"))]
fn bench_cuda(_c: &mut Criterion) {}

criterion_group!(
    benches,
    bench_jpeg_codec,
    bench_resize,
    bench_rotate,
    bench_compare_magick,
    bench_cuda
);
criterion_main!(benches);
