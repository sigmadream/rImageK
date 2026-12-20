use rimagemagick::blob::Blob;
use rimagemagick::coders::pnm::read_pnm;
use rimagemagick::image::{Colorspace, Image};
use rimagemagick::pixel_io::{StorageType, export_image_pixels, import_image_pixels};
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::testing::{
    all_resize_case_specs, assert_images_exact, assert_images_near, assert_images_per_channel,
    compare_images, compare_resize_reference_case, find_magick_binary, imagemagick_tests_dir,
    make_alpha_edge, make_checker, make_coord_grid, make_gradient_x, make_resize_filter_pattern,
    make_solid, parse_resize_reference_file, run_oracle_magick, run_resize_reference_suite,
};

#[test]
fn comparison_assertions_exact_near_and_per_channel() {
    let a = make_solid(4, 4, Colorspace::SRgb, false, &[100.0, 200.0, 300.0]).unwrap();
    let mut b = a.clone();
    assert_images_exact(&a, &b);

    b.set_pixel(2, 3, &[101.0, 200.0, 300.0]).unwrap();
    let report = compare_images(&b, &a, 0.0).unwrap();
    let mismatch = report.first_mismatch.expect("expected mismatch");
    assert_eq!((mismatch.x, mismatch.y, mismatch.channel), (2, 3, 0));
    assert_eq!(mismatch.diff, 1.0);

    assert_images_near(&b, &a, 1.0, 0.001);
    assert_images_per_channel(&b, &a, &[1.0, 0.0, 0.0], Some(0.001));
}

#[test]
#[should_panic(expected = "at (1, 2) channel 1")]
fn assert_images_exact_reports_first_mismatch_coordinates() {
    let a = make_solid(3, 3, Colorspace::SRgb, false, &[10.0, 20.0, 30.0]).unwrap();
    let mut b = a.clone();
    b.set_pixel(1, 2, &[10.0, 25.0, 30.0]).unwrap();
    assert_images_exact(&b, &a);
}

#[test]
fn synthetic_fixtures_produce_expected_patterns() {
    let solid = make_solid(2, 2, Colorspace::Gray, false, &[1234.0]).unwrap();
    assert_eq!(solid.pixel(1, 1).unwrap(), &[1234.0]);

    let checker = make_checker(2, 2, Colorspace::Gray, false, &[0.0], &[QUANTUM_RANGE]).unwrap();
    assert_eq!(checker.pixel(0, 0).unwrap(), &[0.0]);
    assert_eq!(checker.pixel(1, 0).unwrap(), &[QUANTUM_RANGE]);
    assert_eq!(checker.pixel(0, 1).unwrap(), &[QUANTUM_RANGE]);
    assert_eq!(checker.pixel(1, 1).unwrap(), &[0.0]);

    let grid = make_coord_grid(4, 4).unwrap();
    assert_ne!(grid.pixel(1, 2).unwrap(), grid.pixel(2, 1).unwrap());

    let grad = make_gradient_x(5, 2).unwrap();
    assert_eq!(grad.pixel(0, 0).unwrap()[0], 0.0);
    assert_eq!(grad.pixel(4, 0).unwrap()[0], QUANTUM_RANGE);

    let alpha_edge = make_alpha_edge(4, 2).unwrap();
    assert_eq!(
        alpha_edge.pixel(0, 0).unwrap(),
        &[QUANTUM_RANGE, 0.0, 0.0, QUANTUM_RANGE]
    );
    assert_eq!(alpha_edge.pixel(3, 0).unwrap(), &[0.0, 0.0, 0.0, 0.0]);

    let pat = make_resize_filter_pattern(8, 6, Colorspace::SRgb, false).unwrap();
    assert_eq!(pat.pixel(0, 0).unwrap(), &[0.0, 257.0, 514.0]);
    let (x, y) = (3usize, 2usize);
    assert_eq!(
        pat.pixel(x, y).unwrap(),
        &[
            ((x * 1103 + y * 917) % 65536) as f32,
            ((x * 1103 + y * 917 + 257) % 65536) as f32,
            ((x * 1103 + y * 917 + 514) % 65536) as f32,
        ]
    );
}

#[test]
fn golden_oracle_magick_bridge_matches_rose_pnm() {
    assert!(
        find_magick_binary().is_some(),
        "original `magick` binary must be installed for golden oracle tests"
    );

    let rose_path = imagemagick_tests_dir().join("rose.pnm");
    let rose_bytes = Blob::from_file(&rose_path).unwrap();
    let expected = read_pnm(rose_bytes.as_bytes()).unwrap();

    let oracle_identity = run_oracle_magick(&[], rose_bytes.as_bytes()).unwrap();
    assert_images_exact(&oracle_identity, &expected);

    let oracle_double_flip = run_oracle_magick(&["-flip", "-flip"], rose_bytes.as_bytes()).unwrap();
    assert_images_exact(&oracle_double_flip, &expected);
}

#[test]
fn resize_filter_pixels_reference_parser_and_runner() {
    let ref_path = imagemagick_tests_dir().join("resize-filter-pixels.q16.txt");
    let cases = parse_resize_reference_file(&ref_path).unwrap();
    let specs = all_resize_case_specs();
    assert_eq!(cases.len(), 12);
    assert_eq!(specs.len(), 12);

    for (spec, case) in specs.iter().zip(cases.iter()) {
        assert_eq!(case.name, spec.name);
        assert_eq!(case.width, spec.dst_width);
        assert_eq!(case.height, spec.dst_height);
    }

    let red_only = cases.iter().find(|c| c.name == "rgb-red-only").unwrap();
    let mut perturbed_filtered = red_only.to_image(Colorspace::SRgb, false).unwrap();
    perturbed_filtered.pixel_mut(0, 0).unwrap()[0] += 1.0;
    assert_eq!(
        compare_resize_reference_case(red_only, &perturbed_filtered).unwrap(),
        1
    );

    let mut perturbed_copied = red_only.to_image(Colorspace::SRgb, false).unwrap();
    perturbed_copied.pixel_mut(0, 0).unwrap()[1] += 1.0;
    assert!(compare_resize_reference_case(red_only, &perturbed_copied).is_err());

    let write_mask_case = cases.iter().find(|c| c.name == "rgb-write-mask").unwrap();
    let mut masked_img = Image::new(
        write_mask_case.width,
        write_mask_case.height,
        Colorspace::SRgb,
        false,
    )
    .unwrap();
    let mut mask = Vec::with_capacity(write_mask_case.width * write_mask_case.height);
    for y in 0..write_mask_case.height {
        for x in 0..write_mask_case.width {
            masked_img
                .set_pixel(
                    x,
                    y,
                    &[
                        write_mask_case.sample(x, y, 0) as f32,
                        write_mask_case.sample(x, y, 1) as f32,
                        write_mask_case.sample(x, y, 2) as f32,
                    ],
                )
                .unwrap();
            mask.push(write_mask_case.sample(x, y, 3) as f32);
        }
    }
    masked_img.set_write_mask(Some(mask.clone())).unwrap();
    assert_eq!(
        compare_resize_reference_case(write_mask_case, &masked_img).unwrap(),
        0
    );
    mask[0] = (mask[0] + 1.0) % 65536.0;
    masked_img.set_write_mask(Some(mask)).unwrap();
    assert!(compare_resize_reference_case(write_mask_case, &masked_img).is_err());

    // Runner enforces mismatch errors rather than accepting arbitrary output
    let mismatch = run_resize_reference_suite(&cases, |spec, _input| {
        Image::new(
            spec.dst_width,
            spec.dst_height,
            spec.colorspace,
            spec.has_alpha,
        )
    });
    assert!(mismatch.is_err());
}

#[test]
fn validate_import_export_pixels_contract() {
    let rose_path = imagemagick_tests_dir().join("rose.pnm");
    let rose_bytes = Blob::from_file(&rose_path).unwrap();
    let rose = read_pnm(rose_bytes.as_bytes()).unwrap();

    let maps = ["rgb", "rgba", "bgr", "cmyk", "i"];
    let storages = [
        StorageType::Char,
        StorageType::Short,
        StorageType::Long,
        StorageType::Float,
        StorageType::Double,
    ];

    for map in maps {
        for storage in storages {
            let mut reference = match map {
                "rgba" => {
                    let mut img =
                        Image::new(rose.width(), rose.height(), Colorspace::SRgb, true).unwrap();
                    for y in 0..rose.height() {
                        for x in 0..rose.width() {
                            let p = rose.pixel(x, y).unwrap();
                            img.set_pixel(x, y, &[p[0], p[1], p[2], QUANTUM_RANGE])
                                .unwrap();
                        }
                    }
                    img
                }
                "cmyk" => {
                    let mut img =
                        Image::new(rose.width(), rose.height(), Colorspace::Cmyk, false).unwrap();
                    for y in 0..rose.height() {
                        for x in 0..rose.width() {
                            let p = rose.pixel(x, y).unwrap();
                            img.set_pixel(
                                x,
                                y,
                                &[
                                    QUANTUM_RANGE - p[0],
                                    QUANTUM_RANGE - p[1],
                                    QUANTUM_RANGE - p[2],
                                    0.0,
                                ],
                            )
                            .unwrap();
                        }
                    }
                    img
                }
                "i" => {
                    let mut img =
                        Image::new(rose.width(), rose.height(), Colorspace::Gray, false).unwrap();
                    for y in 0..rose.height() {
                        for x in 0..rose.width() {
                            let p = rose.pixel(x, y).unwrap();
                            img.set_pixel(x, y, &[p[0]]).unwrap();
                        }
                    }
                    img
                }
                _ => rose.clone(),
            };

            let (w, h) = (reference.width(), reference.height());
            let exported = export_image_pixels(&reference, 0, 0, w, h, map, storage).unwrap();

            reference.fill_background().unwrap();
            import_image_pixels(&mut reference, 0, 0, w, h, map, storage, &exported).unwrap();

            let mut reconstruct =
                Image::new(w, h, reference.colorspace(), reference.has_alpha()).unwrap();
            reconstruct.fill_background().unwrap();
            import_image_pixels(&mut reconstruct, 0, 0, w, h, map, storage, &exported).unwrap();

            assert_images_exact(&reconstruct, &reference);
        }
    }
}
