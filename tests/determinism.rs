use rimagemagick::colorspace::{
    rgb_slice_to_ycbcr, rgb_slice_to_ycbcr_single, ycbcr_slice_to_rgb, ycbcr_slice_to_rgb_single,
};
use rimagemagick::distort::{
    DistortMethod, affine_transform_image, affine_transform_image_single, distort_image,
    distort_image_single, shear_rotate_image, shear_rotate_image_single,
};
use rimagemagick::geometry::AffineMatrix;
use rimagemagick::image::{Colorspace, Image};
use rimagemagick::resize::{
    FilterType, resize_image, resize_image_single, scale_image, scale_image_single,
};
use rimagemagick::simd::{
    scale_chars_to_quanta, scale_chars_to_quanta_scalar, scale_quanta_to_chars,
    scale_quanta_to_chars_scalar,
};
use rimagemagick::testing::make_resize_filter_pattern;
use rimagemagick::transform::{
    flip_image, flip_image_single, flop_image, flop_image_single, integral_rotate_image,
    integral_rotate_image_single,
};

fn assert_bitwise_equal(actual: &Image, expected: &Image, label: &str) {
    assert_eq!(actual.width(), expected.width(), "{label}: width mismatch");
    assert_eq!(
        actual.height(),
        expected.height(),
        "{label}: height mismatch"
    );
    assert_eq!(
        actual.channels(),
        expected.channels(),
        "{label}: channel count mismatch"
    );
    for (idx, (&a, &e)) in actual
        .pixels()
        .iter()
        .zip(expected.pixels().iter())
        .enumerate()
    {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}: bitwise mismatch at sample index {idx} ({a} vs {e})"
        );
    }
}

#[test]
fn resize_and_scale_single_vs_parallel_are_bitwise_deterministic() {
    let rgb = make_resize_filter_pattern(97, 73, Colorspace::SRgb, false).unwrap();
    let rgba = make_resize_filter_pattern(83, 61, Colorspace::SRgb, true).unwrap();

    for (dst_w, dst_h) in [(48, 37), (150, 110), (97, 40)] {
        for filter in [
            FilterType::Lanczos,
            FilterType::Mitchell,
            FilterType::Triangle,
        ] {
            let single = resize_image_single(&rgb, dst_w, dst_h, filter, 1.0).unwrap();
            let parallel = resize_image(&rgb, dst_w, dst_h, filter, 1.0).unwrap();
            assert_bitwise_equal(
                &parallel,
                &single,
                &format!("resize rgb {filter:?} {dst_w}x{dst_h}"),
            );
        }
        let s_scale = scale_image_single(&rgb, dst_w, dst_h).unwrap();
        let p_scale = scale_image(&rgb, dst_w, dst_h).unwrap();
        assert_bitwise_equal(&p_scale, &s_scale, &format!("scale rgb {dst_w}x{dst_h}"));
    }

    let s_rgba = resize_image_single(&rgba, 120, 90, FilterType::Lanczos, 1.0).unwrap();
    let p_rgba = resize_image(&rgba, 120, 90, FilterType::Lanczos, 1.0).unwrap();
    assert_bitwise_equal(&p_rgba, &s_rgba, "resize rgba lanczos");
}

#[test]
fn transform_and_rotate_single_vs_parallel_are_bitwise_deterministic() {
    let img = make_resize_filter_pattern(128, 96, Colorspace::SRgb, false).unwrap();

    assert_bitwise_equal(
        &flip_image(&img).unwrap(),
        &flip_image_single(&img).unwrap(),
        "flip",
    );
    assert_bitwise_equal(
        &flop_image(&img).unwrap(),
        &flop_image_single(&img).unwrap(),
        "flop",
    );

    for deg in [90, 180, 270] {
        assert_bitwise_equal(
            &integral_rotate_image(&img, deg).unwrap(),
            &integral_rotate_image_single(&img, deg).unwrap(),
            &format!("rotate {deg}"),
        );
    }

    for deg in [17.3, 45.0, 132.5, 290.0] {
        assert_bitwise_equal(
            &shear_rotate_image(&img, deg).unwrap(),
            &shear_rotate_image_single(&img, deg).unwrap(),
            &format!("shear_rotate {deg}"),
        );
    }
}

#[test]
fn affine_and_distort_single_vs_parallel_are_bitwise_deterministic() {
    let img = make_resize_filter_pattern(96, 80, Colorspace::SRgb, false).unwrap();
    let affine = AffineMatrix {
        sx: 0.9,
        rx: 0.15,
        ry: -0.1,
        sy: 1.05,
        tx: 4.0,
        ty: -2.0,
    };
    assert_bitwise_equal(
        &affine_transform_image(&img, &affine).unwrap(),
        &affine_transform_image_single(&img, &affine).unwrap(),
        "affine_transform",
    );

    let srt_args = [1.1, 23.0];
    assert_bitwise_equal(
        &distort_image(&img, DistortMethod::ScaleRotateTranslate, &srt_args, true).unwrap(),
        &distort_image_single(&img, DistortMethod::ScaleRotateTranslate, &srt_args, true).unwrap(),
        "distort SRT",
    );

    let persp_args = [
        0.0, 0.0, 5.0, 3.0, 95.0, 0.0, 90.0, 6.0, 0.0, 79.0, 2.0, 76.0, 95.0, 79.0, 93.0, 75.0,
    ];
    assert_bitwise_equal(
        &distort_image(&img, DistortMethod::Perspective, &persp_args, false).unwrap(),
        &distort_image_single(&img, DistortMethod::Perspective, &persp_args, false).unwrap(),
        "distort Perspective",
    );

    assert_bitwise_equal(
        &distort_image(&img, DistortMethod::BilinearReverse, &persp_args, false).unwrap(),
        &distort_image_single(&img, DistortMethod::BilinearReverse, &persp_args, false).unwrap(),
        "distort BilinearReverse",
    );
}

#[test]
fn ycbcr_and_quantum_batch_single_vs_parallel_are_bitwise_deterministic() {
    let pixel_count = 4097usize;
    let mut rgb = Vec::with_capacity(pixel_count * 3);
    for i in 0..pixel_count {
        let t = (i % 256) as f64 / 255.0;
        rgb.push(t);
        rgb.push(((i * 7) % 256) as f64 / 255.0);
        rgb.push(((i * 13) % 256) as f64 / 255.0);
    }

    let mut y_single = vec![0.0; rgb.len()];
    let mut y_parallel = vec![0.0; rgb.len()];
    rgb_slice_to_ycbcr_single(&rgb, &mut y_single);
    rgb_slice_to_ycbcr(&rgb, &mut y_parallel);
    for (i, (a, b)) in y_parallel.iter().zip(y_single.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "rgb->ycbcr mismatch at {i}");
    }

    let mut r_single = vec![0.0; rgb.len()];
    let mut r_parallel = vec![0.0; rgb.len()];
    ycbcr_slice_to_rgb_single(&y_single, &mut r_single);
    ycbcr_slice_to_rgb(&y_parallel, &mut r_parallel);
    for (i, (a, b)) in r_parallel.iter().zip(r_single.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "ycbcr->rgb mismatch at {i}");
    }

    let chars: Vec<u8> = (0..pixel_count).map(|i| (i % 256) as u8).collect();
    let mut q_scalar = vec![0.0_f32; chars.len()];
    let mut q_simd = vec![0.0_f32; chars.len()];
    scale_chars_to_quanta_scalar(&chars, &mut q_scalar);
    scale_chars_to_quanta(&chars, &mut q_simd);
    for (i, (a, b)) in q_simd.iter().zip(q_scalar.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "char->quantum mismatch at {i}");
    }

    let mut c_scalar = vec![0u8; q_scalar.len()];
    let mut c_simd = vec![0u8; q_simd.len()];
    scale_quanta_to_chars_scalar(&q_scalar, &mut c_scalar);
    scale_quanta_to_chars(&q_simd, &mut c_simd);
    assert_eq!(c_simd, c_scalar);
}
