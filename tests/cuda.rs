#![cfg(feature = "cuda")]

use rimagemagick::cuda;
use rimagemagick::distort::{
    DistortMethod, affine_transform_image, distort_image, distort_resize_image, shear_image,
    shear_rotate_image,
};
use rimagemagick::geometry::AffineMatrix;
use rimagemagick::image::{ChannelMask, Colorspace, PixelTrait};
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::resize::{FilterType, resize_image};
use rimagemagick::testing::{
    assert_images_exact, assert_images_near, make_alpha_edge, make_resize_filter_pattern,
};
use rimagemagick::virtual_pixel::VirtualPixelMethod;

#[test]
fn cuda_device_initializes_and_reports_name() {
    assert!(cuda::is_available(), "CUDA device should be available");
    let name = cuda::device_name().expect("device_name failed");
    assert!(!name.is_empty(), "CUDA device name should not be empty");
}

#[test]
fn cuda_resize_matches_cpu_across_filters_and_layouts() {
    let rgb = make_resize_filter_pattern(97, 73, Colorspace::SRgb, false).unwrap();
    let rgba = make_alpha_edge(64, 48).unwrap();
    let gray = make_resize_filter_pattern(61, 53, Colorspace::Gray, false).unwrap();
    let cmyk = make_resize_filter_pattern(45, 39, Colorspace::Cmyk, false).unwrap();

    for filter in [
        FilterType::Point,
        FilterType::Box,
        FilterType::Triangle,
        FilterType::Catrom,
        FilterType::Mitchell,
        FilterType::Lanczos,
        FilterType::Gaussian,
        FilterType::MagicKernelSharp2013,
    ] {
        for (dst_w, dst_h) in [(48, 37), (150, 110), (97, 73), (97, 40)] {
            let cpu = resize_image(&rgb, dst_w, dst_h, filter, 1.0).unwrap();
            let gpu = cuda::resize_image(&rgb, dst_w, dst_h, filter, 1.0).unwrap();
            assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
        }
    }

    // Premultiplied alpha edge (no dark halo) + blur != 1.0
    for (dst_w, dst_h) in [(32, 24), (110, 75)] {
        let cpu = resize_image(&rgba, dst_w, dst_h, FilterType::Lanczos, 1.25).unwrap();
        let gpu = cuda::resize_image(&rgba, dst_w, dst_h, FilterType::Lanczos, 1.25).unwrap();
        assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
    }

    // Grayscale & CMYK
    for img in [&gray, &cmyk] {
        let cpu = resize_image(img, 30, 28, FilterType::Mitchell, 1.0).unwrap();
        let gpu = cuda::resize_image(img, 30, 28, FilterType::Mitchell, 1.0).unwrap();
        assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
    }

    // Channel mask + protected channel + write mask
    let mut masked = rgb.clone();
    masked.set_channel_mask(ChannelMask::RED);
    masked.set_channel_trait(1, PixelTrait::COPY).unwrap();
    let mask: Vec<f32> = (0..masked.width() * masked.height())
        .map(|i| if i % 3 == 0 { 0.0 } else { QUANTUM_RANGE })
        .collect();
    masked.set_write_mask(Some(mask)).unwrap();

    let cpu = resize_image(&masked, 60, 50, FilterType::Lanczos, 1.0).unwrap();
    let gpu = cuda::resize_image(&masked, 60, 50, FilterType::Lanczos, 1.0).unwrap();
    assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
}

#[test]
fn cuda_distort_matches_cpu_across_methods_and_virtual_pixels() {
    let mut rgba = make_resize_filter_pattern(83, 61, Colorspace::SRgb, true).unwrap();
    rgba.set_background_color([12345.0, 23456.0, 34567.0, 45678.0]);

    let cases: &[(DistortMethod, Vec<f64>, bool)] = &[
        (
            DistortMethod::AffineProjection,
            vec![0.9, 0.25, -0.15, 1.1, 4.0, -3.0],
            true,
        ),
        (
            DistortMethod::Affine,
            vec![
                0.0, 0.0, 5.0, 3.0, 82.0, 0.0, 78.0, 6.0, 0.0, 60.0, 2.0, 56.0,
            ],
            true,
        ),
        (DistortMethod::ScaleRotateTranslate, vec![1.2, 27.5], true),
        (
            DistortMethod::PerspectiveProjection,
            vec![1.1, 0.1, -3.0, 0.05, 0.9, 2.0, 0.001, 0.0005],
            false,
        ),
        (
            DistortMethod::Perspective,
            vec![
                0.0, 0.0, 5.0, 3.0, 82.0, 0.0, 77.0, 4.0, 0.0, 60.0, 2.0, 58.0, 82.0, 60.0, 79.0,
                54.0,
            ],
            false,
        ),
        (
            DistortMethod::BilinearReverse,
            vec![
                0.0, 0.0, 5.0, 3.0, 82.0, 0.0, 77.0, 4.0, 0.0, 60.0, 2.0, 58.0, 82.0, 60.0, 79.0,
                54.0,
            ],
            false,
        ),
        (
            DistortMethod::BilinearForward,
            vec![
                0.0, 0.0, 5.0, 3.0, 82.0, 0.0, 77.0, 4.0, 0.0, 60.0, 2.0, 58.0, 82.0, 60.0, 79.0,
                54.0,
            ],
            false,
        ),
    ];

    for vp in [
        VirtualPixelMethod::Edge,
        VirtualPixelMethod::Background,
        VirtualPixelMethod::Transparent,
        VirtualPixelMethod::Black,
        VirtualPixelMethod::White,
        VirtualPixelMethod::Gray,
        VirtualPixelMethod::Mirror,
        VirtualPixelMethod::Tile,
        VirtualPixelMethod::Dither,
    ] {
        rgba.set_virtual_pixel_method(vp);
        for (method, args, best_fit) in cases {
            let cpu = distort_image(&rgba, *method, args, *best_fit).unwrap();
            let gpu = cuda::distort_image(&rgba, *method, args, *best_fit).unwrap();
            assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
        }
    }

    let affine = AffineMatrix {
        sx: 0.85,
        rx: 0.3,
        ry: -0.25,
        sy: 1.05,
        tx: 6.0,
        ty: -2.0,
    };
    let cpu_aff = affine_transform_image(&rgba, &affine).unwrap();
    let gpu_aff = cuda::affine_transform_image(&rgba, &affine).unwrap();
    assert_images_near(&gpu_aff, &cpu_aff, 1.0, 1.0e-4);

    let cpu_dr = distort_resize_image(&rgba, 120, 45).unwrap();
    let gpu_dr = cuda::distort_resize_image(&rgba, 120, 45).unwrap();
    assert_images_near(&gpu_dr, &cpu_dr, 1.0, 1.0e-4);
}

#[test]
fn cuda_shear_and_rotate_match_cpu() {
    let rgba = make_resize_filter_pattern(83, 61, Colorspace::SRgb, true).unwrap();

    for (xs, ys) in [(8.0, -5.0), (-12.5, 6.0), (0.0, 10.0)] {
        let cpu = shear_image(&rgba, xs, ys).unwrap();
        let gpu = cuda::shear_image(&rgba, xs, ys).unwrap();
        assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
    }

    for deg in [0.0, 90.0, 180.0, 270.0] {
        let cpu = shear_rotate_image(&rgba, deg).unwrap();
        let gpu = cuda::shear_rotate_image(&rgba, deg).unwrap();
        assert_images_exact(&gpu, &cpu);
    }

    for deg in [15.0, -22.5, 115.0, 210.0, 320.0] {
        let cpu = shear_rotate_image(&rgba, deg).unwrap();
        let gpu = cuda::shear_rotate_image(&rgba, deg).unwrap();
        assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
    }
}

#[test]
fn cuda_resize_4k_downscale_matches_cpu() {
    let img_4k = make_resize_filter_pattern(3840, 2160, Colorspace::SRgb, false).unwrap();
    let cpu = resize_image(&img_4k, 1920, 1080, FilterType::Lanczos, 1.0).unwrap();
    let gpu = cuda::resize_image(&img_4k, 1920, 1080, FilterType::Lanczos, 1.0).unwrap();
    assert_images_near(&gpu, &cpu, 1.0, 1.0e-4);
}
