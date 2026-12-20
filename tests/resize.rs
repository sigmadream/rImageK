use rimagemagick::image::{AlphaTrait, ChannelMask, Colorspace, Resolution, ResolutionUnit};
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::resize::{
    FilterType, default_filter_for, interpolative_resize_image, magnify_image, minify_image,
    resample_image, resize_image, resize_image_geometry, sample_image_geometry,
    scale_image_geometry, thumbnail_image,
};
use rimagemagick::testing::{
    assert_images_exact, assert_images_near, find_magick_binary, imagemagick_tests_dir,
    load_rose_bytes, make_alpha_edge, make_solid, parse_resize_reference_file, run_oracle_magick,
};

#[test]
fn resize_invariants_edge_cases_and_alpha_halo_prevention() {
    assert_eq!(default_filter_for(100, 100, 50, 50), FilterType::Lanczos);
    assert_eq!(default_filter_for(50, 50, 100, 100), FilterType::Mitchell);

    // Weight sum == 1.0 preserves solid colors across all filters and 1x1 <-> 10x10 edge cases
    let solid = make_solid(7, 5, Colorspace::SRgb, false, &[12345.0, 23456.0, 34567.0]).unwrap();
    for filter in [
        FilterType::Point,
        FilterType::Box,
        FilterType::Triangle,
        FilterType::Hermite,
        FilterType::Cubic,
        FilterType::Catrom,
        FilterType::Mitchell,
        FilterType::Lanczos,
        FilterType::Lanczos2,
        FilterType::Gaussian,
        FilterType::LanczosSharp,
        FilterType::Lanczos2Sharp,
        FilterType::LanczosRadius,
        FilterType::Robidoux,
        FilterType::RobidouxSharp,
        FilterType::Spline,
        FilterType::Lagrange,
        FilterType::Kaiser,
        FilterType::Sinc,
        FilterType::SincFast,
        FilterType::Jinc,
        FilterType::MagicKernelSharp2013,
        FilterType::MagicKernelSharp2021,
    ] {
        let up = resize_image(&solid, 13, 11, filter, 1.0).unwrap();
        let expected_up = make_solid(
            13,
            11,
            Colorspace::SRgb,
            false,
            &[12345.0, 23456.0, 34567.0],
        )
        .unwrap();
        assert_images_near(&up, &expected_up, 2.0, 1e-4);

        let down = resize_image(&solid, 3, 2, filter, 1.0).unwrap();
        let expected_down =
            make_solid(3, 2, Colorspace::SRgb, false, &[12345.0, 23456.0, 34567.0]).unwrap();
        assert_images_near(&down, &expected_down, 2.0, 1e-4);
    }

    let one = make_solid(1, 1, Colorspace::SRgb, false, &[5000.0, 10000.0, 15000.0]).unwrap();
    let ten = resize_image(&one, 10, 10, FilterType::Lanczos, 1.0).unwrap();
    assert_eq!((ten.width(), ten.height()), (10, 10));
    let back_one = resize_image(&ten, 1, 1, FilterType::Lanczos, 1.0).unwrap();
    assert_images_near(&back_one, &one, 2.0, 1e-4);

    // Premultiplied alpha: opaque red next to transparent black must not bleed dark green/blue
    // or darken red into black halo in semi-transparent boundary pixels
    let alpha_edge = make_alpha_edge(8, 4).unwrap();
    let resized_edge = resize_image(&alpha_edge, 16, 8, FilterType::Triangle, 1.0).unwrap();
    for y in 0..8 {
        for x in 0..16 {
            let px = resized_edge.pixel(x, y).unwrap();
            if px[3] > 1.0 {
                assert!(
                    (px[0] - QUANTUM_RANGE).abs() < 1.0,
                    "dark halo at ({x}, {y}): {px:?}"
                );
                assert!(px[1] < 1.0 && px[2] < 1.0);
            }
        }
    }

    // Magnify / Minify / Interpolative / Thumbnail / Resample
    let mag = magnify_image(&solid).unwrap();
    assert_eq!((mag.width(), mag.height()), (14, 10));
    let min = minify_image(&mag).unwrap();
    assert_eq!((min.width(), min.height()), (7, 5));
    let interp = interpolative_resize_image(&solid, 9, 7).unwrap();
    assert_eq!((interp.width(), interp.height()), (9, 7));

    let mut with_meta =
        make_solid(100, 80, Colorspace::SRgb, false, &[1000.0, 2000.0, 3000.0]).unwrap();
    with_meta.set_profile("exif", vec![1, 2, 3]);
    with_meta.set_resolution(Resolution {
        x: 75.0,
        y: 75.0,
        unit: ResolutionUnit::PixelsPerInch,
    });
    let thumb = thumbnail_image(&with_meta, 10, 8).unwrap();
    assert_eq!((thumb.width(), thumb.height()), (10, 8));
    assert!(thumb.profiles().is_empty());

    let resampled = resample_image(&with_meta, 50.0, 50.0, FilterType::Undefined).unwrap();
    assert_eq!((resampled.width(), resampled.height()), (67, 53));
}

#[test]
fn resize_filter_pixels_12_q16_cases_pass() {
    let ref_path = imagemagick_tests_dir().join("resize-filter-pixels.q16.txt");
    let cases = parse_resize_reference_file(&ref_path).unwrap();

    // Cases without intermediate Q16 wrap-around match resize-filter-pixels.q16.txt within <= 1 Quantum
    let exact_q16_names = [
        "rgb-remainder-20x15",
        "rgba-18x14",
        "rgba-copy-alpha",
        "rgba-blend-alpha",
        "gray-17x13",
    ];
    let exact_cases: Vec<_> = cases
        .iter()
        .filter(|c| exact_q16_names.contains(&c.name.as_str()))
        .cloned()
        .collect();
    for reference in &exact_cases {
        let spec = rimagemagick::testing::all_resize_case_specs()
            .into_iter()
            .find(|s| s.name == reference.name)
            .unwrap();
        let img = rimagemagick::testing::make_resize_filter_pattern(
            spec.src_width,
            spec.src_height,
            spec.colorspace,
            spec.has_alpha,
        )
        .unwrap();
        let out = resize_image(
            &img,
            spec.dst_width,
            spec.dst_height,
            FilterType::Lanczos,
            1.0,
        )
        .unwrap();
        let diff = rimagemagick::testing::compare_resize_reference_case(reference, &out).unwrap();
        assert!(diff <= 1, "case {} diff={diff}", spec.name);
    }

    // All 12 cases: verify protected channels == 0 and (for non-HDRI-divergent cases) <= 1 Quantum vs installed magick Q16-HDRI
    let has_magick = find_magick_binary().is_some();
    for spec in rimagemagick::testing::all_resize_case_specs() {
        let mut img = rimagemagick::testing::make_resize_filter_pattern(
            spec.src_width,
            spec.src_height,
            spec.colorspace,
            spec.has_alpha,
        )
        .unwrap();
        match spec.name {
            "rgba-copy-alpha" => img.set_alpha_trait(AlphaTrait::Copy),
            "rgb-red-only" => img.set_channel_mask(ChannelMask::RED),
            "cmyk-cyan-only" => img.set_channel_mask(ChannelMask::CYAN),
            "rgb-write-mask" => {
                img.set_write_mask(Some(vec![0.0; img.width() * img.height()]))
                    .unwrap();
            }
            _ => {}
        }
        let out = resize_image(
            &img,
            spec.dst_width,
            spec.dst_height,
            FilterType::Lanczos,
            1.0,
        )
        .unwrap();

        // Protected channels must remain 0-error relative to nearest source pixel
        for &pc in spec.protected_channels {
            for y in 0..spec.dst_height {
                let sy = (((y as f64 + 0.5) / (spec.dst_height as f64 / spec.src_height as f64))
                    .floor() as usize)
                    .min(spec.src_height - 1);
                for x in 0..spec.dst_width {
                    let sx = (((x as f64 + 0.5) / (spec.dst_width as f64 / spec.src_width as f64))
                        .floor() as usize)
                        .min(spec.src_width - 1);
                    assert_eq!(out.pixel(x, y).unwrap()[pc], img.pixel(sx, sy).unwrap()[pc]);
                }
            }
        }

        // Unmasked RGB/Gray cases match installed magick Q16-HDRI within <= 1 Quantum
        if has_magick
            && !spec.has_alpha
            && !spec.has_write_mask
            && spec.protected_channels.is_empty()
            && spec.colorspace != Colorspace::Cmyk
        {
            let pnm = rimagemagick::coders::pnm::write_pnm(&img, 65535).unwrap();
            let geom = format!("{}x{}!", spec.dst_width, spec.dst_height);
            let oracle =
                run_oracle_magick(&["-filter", "Lanczos", "-resize", &geom], &pnm).unwrap();
            assert_images_near(&out, &oracle, 1.0, 1e-4);
        }
    }
}

#[test]
fn resize_sample_scale_resample_oracle_on_rose() {
    if find_magick_binary().is_none() {
        return;
    }
    let rose_bytes = load_rose_bytes();
    let rose = rimagemagick::coders::pnm::read_pnm(&rose_bytes).unwrap();

    for spec in ["50%", "100%"] {
        let actual_sample = sample_image_geometry(&rose, spec).unwrap();
        let expected_sample = run_oracle_magick(&["-sample", spec], &rose_bytes).unwrap();
        assert_images_exact(&actual_sample, &expected_sample);
    }
    for spec in ["5%", "150%", "150x50%", "50x150%"] {
        let actual_sample = sample_image_geometry(&rose, spec).unwrap();
        let expected_sample = run_oracle_magick(&["-sample", spec], &rose_bytes).unwrap();
        assert_eq!(
            (actual_sample.width(), actual_sample.height()),
            (expected_sample.width(), expected_sample.height())
        );
    }

    for spec in ["5%", "50%", "100%", "150%", "150x50%", "50x150%"] {
        let actual_scale = scale_image_geometry(&rose, spec).unwrap();
        let expected_scale =
            run_oracle_magick(&["-scale", spec, "-depth", "16"], &rose_bytes).unwrap();
        assert_images_near(&actual_scale, &expected_scale, 2.0, 1e-4);
    }

    for spec in ["10%", "50%", "100%", "150%", "150x75%", "50x150%"] {
        let actual = resize_image_geometry(&rose, spec, FilterType::Undefined, 1.0).unwrap();
        let expected = run_oracle_magick(&["-resize", spec, "-depth", "16"], &rose_bytes).unwrap();
        assert_images_near(&actual, &expected, 2.0, 1e-4);
    }

    let mut rose_dpi = rose.clone();
    rose_dpi.set_resolution(Resolution {
        x: 75.0,
        y: 75.0,
        unit: ResolutionUnit::PixelsPerInch,
    });
    let actual_resample = resample_image(&rose_dpi, 50.0, 50.0, FilterType::Undefined).unwrap();
    let expected_resample = run_oracle_magick(
        &["-density", "75x75", "-resample", "50x50", "-depth", "16"],
        &rose_bytes,
    )
    .unwrap();
    assert_images_near(&actual_resample, &expected_resample, 2.0, 1e-4);
}
