use rimagemagick::coders::jpeg::{JpegReadOptions, JpegWriteOptions, read_jpeg, write_jpeg};
use rimagemagick::distort::{
    DistortMethod, affine_transform_image, deskew_image, distort_image, distort_resize_image,
    rotate_image, shear_image, shear_rotate_image,
};
use rimagemagick::exif;
use rimagemagick::geometry::{AffineMatrix, GravityType};
use rimagemagick::image::{Colorspace, Image, Orientation, Rectangle};
use rimagemagick::quantum::{QUANTUM_RANGE, QUANTUM_RANGE_F64};
use rimagemagick::resize::{FilterType, magnify_image, resize_image_geometry};
use rimagemagick::testing::{
    assert_images_exact, assert_images_near, find_magick_binary, load_rose_bytes, make_coord_grid,
    make_solid, run_oracle_magick,
};
use rimagemagick::transform::{
    auto_orient_image, crop_image, excerpt_image, flip_image, integral_rotate_image,
};
use rimagemagick::virtual_pixel::VirtualPixelMethod;

fn center_crop(img: &Image, w: usize, h: usize) -> Image {
    let x = ((img.width() - w) / 2) as isize;
    let y = ((img.height() - h) / 2) as isize;
    excerpt_image(img, Rectangle::new(w, h, x, y)).unwrap()
}

#[test]
fn shear_rotate_deskew_affine_and_distort_methods() {
    let mut grid = make_coord_grid(20, 16).unwrap();
    grid.set_virtual_pixel_method(VirtualPixelMethod::Edge);

    // Shear & ShearRotate (0/90/180/270 fast path + arbitrary angle)
    let sheared = shear_image(&grid, 25.0, 20.0).unwrap();
    assert!(sheared.width() > 20 && sheared.height() > 16);

    assert_images_exact(
        &shear_rotate_image(&grid, 90.0).unwrap(),
        &integral_rotate_image(&grid, 90).unwrap(),
    );
    let rot15 = rotate_image(&grid, 15.0).unwrap();
    assert!(rot15.width() > 20 && rot15.height() > 16);

    // Deskew on a slightly rotated white-on-black bar
    let mut bar = make_solid(32, 32, Colorspace::Gray, false, &[0.0]).unwrap();
    bar.set_background_color([0.0, 0.0, 0.0, QUANTUM_RANGE]);
    for y in 14..18 {
        for x in 4..28 {
            bar.set_pixel(x, y, &[QUANTUM_RANGE]).unwrap();
        }
    }
    let skewed = shear_rotate_image(&bar, 5.0).unwrap();
    let deskewed = deskew_image(&skewed).unwrap();
    assert!(deskewed.width() >= skewed.width() && deskewed.height() >= skewed.height());

    // AffineTransform & Distort methods
    let aff = AffineMatrix {
        sx: 1.0,
        rx: 0.0,
        ry: 0.25,
        sy: 1.0,
        tx: 0.0,
        ty: 0.0,
    };
    let aff_img = affine_transform_image(&grid, &aff).unwrap();
    assert!(aff_img.width() > grid.width());

    let srt = distort_image(
        &grid,
        DistortMethod::ScaleRotateTranslate,
        &[10.0, 8.0, 1.0, 0.0],
        false,
    )
    .unwrap();
    assert_images_near(&srt, &grid, 1.0, 1e-4);

    let aff_pts = distort_image(
        &grid,
        DistortMethod::Affine,
        &[
            0.0, 0.0, 0.0, 0.0, 19.0, 0.0, 19.0, 0.0, 0.0, 15.0, 0.0, 15.0,
        ],
        false,
    )
    .unwrap();
    assert_images_near(&aff_pts, &grid, 1.0, 1e-4);

    let persp_proj = distort_image(
        &grid,
        DistortMethod::PerspectiveProjection,
        &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0],
        false,
    )
    .unwrap();
    assert_images_near(&persp_proj, &grid, 1.0, 1e-4);

    let persp = distort_image(
        &grid,
        DistortMethod::Perspective,
        &[
            0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 16.0, 0.0, 16.0, 20.0, 16.0, 20.0, 16.0,
        ],
        false,
    )
    .unwrap();
    assert_images_near(&persp, &grid, 1.0, 1e-4);

    let bilin_f = distort_image(
        &grid,
        DistortMethod::BilinearForward,
        &[
            0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 16.0, 0.0, 16.0, 20.0, 16.0, 20.0, 16.0,
        ],
        false,
    )
    .unwrap();
    assert_images_near(&bilin_f, &grid, 1.0, 1e-4);

    let bilin_r = distort_image(
        &grid,
        DistortMethod::BilinearReverse,
        &[
            0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 20.0, 0.0, 0.0, 16.0, 0.0, 16.0, 20.0, 16.0, 20.0, 16.0,
        ],
        false,
    )
    .unwrap();
    assert_images_near(&bilin_r, &grid, 1.0, 1e-4);

    let dr = distort_resize_image(&grid, 40, 32).unwrap();
    assert_eq!((dr.width(), dr.height()), (40, 32));
}

#[test]
fn validate_convert_options_oracle_regression_on_rose() {
    if find_magick_binary().is_none() {
        return;
    }
    let rose_bytes = load_rose_bytes();
    let rose = rimagemagick::coders::pnm::read_pnm(&rose_bytes).unwrap();

    // Right-angle rotate via rotate_image (other lossless ops covered in tests/transform.rs)
    for (arg, deg) in [("0", 0.0), ("90", 90.0), ("180", 180.0), ("270", 270.0)] {
        let actual = rotate_image(&rose, deg).unwrap();
        let expected = run_oracle_magick(&["-rotate", arg], &rose_bytes).unwrap();
        assert_images_exact(&actual, &expected);
    }

    // Arbitrary rotate & shear: compare overlapping center against magick oracle
    for (args, res, max_rmse) in [
        (
            &["-rotate", "15", "-depth", "16"][..],
            rotate_image(&rose, 15.0),
            0.04,
        ),
        (
            &["-rotate", "45", "-depth", "16"][..],
            rotate_image(&rose, 45.0),
            0.04,
        ),
        (
            &["-shear", "25x20", "-depth", "16"][..],
            shear_image(&rose, 25.0, 20.0),
            0.06,
        ),
        (
            &["-shear", "45x45", "-depth", "16"][..],
            shear_image(&rose, 45.0, 45.0),
            0.08,
        ),
    ] {
        let actual = res.unwrap();
        let expected = run_oracle_magick(args, &rose_bytes).unwrap();
        let cw = actual.width().min(expected.width());
        let ch = actual.height().min(expected.height());
        let ac = center_crop(&actual, cw, ch);
        let ec = center_crop(&expected, cw, ch);
        assert_images_near(&ac, &ec, QUANTUM_RANGE_F64, max_rmse);
    }

    // +distort AffineProjection best-fit viewport & pixel comparison
    let aff_proj = distort_image(
        &rose,
        DistortMethod::AffineProjection,
        &[1.0, 0.0, 0.785, 1.0, 0.0, 0.0],
        true,
    )
    .unwrap();
    let expected_aff = run_oracle_magick(
        &[
            "+distort",
            "AffineProjection",
            "1,0,0.785,1,0,0",
            "-depth",
            "16",
        ],
        &rose_bytes,
    )
    .unwrap();
    assert!((aff_proj.width() as isize - expected_aff.width() as isize).abs() <= 2);
    assert!((aff_proj.height() as isize - expected_aff.height() as isize).abs() <= 2);
    let cw = aff_proj.width().min(expected_aff.width());
    let ch = aff_proj.height().min(expected_aff.height());
    assert_images_near(
        &center_crop(&aff_proj, cw, ch),
        &center_crop(&expected_aff, cw, ch),
        QUANTUM_RANGE_F64,
        0.08,
    );

    // -resize 150x75% & -magnify (remaining resize/scale/sample/resample covered in tests/resize.rs)
    let actual_150x75 =
        resize_image_geometry(&rose, "150x75%", FilterType::Undefined, 1.0).unwrap();
    let expected_150x75 =
        run_oracle_magick(&["-resize", "150x75%", "-depth", "16"], &rose_bytes).unwrap();
    assert_images_near(&actual_150x75, &expected_150x75, 2.0, 1e-4);

    let actual_mag = magnify_image(&rose).unwrap();
    let expected_mag = run_oracle_magick(&["-magnify", "-depth", "16"], &rose_bytes).unwrap();
    assert_eq!(
        (actual_mag.width(), actual_mag.height()),
        (expected_mag.width(), expected_mag.height())
    );
    assert_images_near(&actual_mag, &expected_mag, QUANTUM_RANGE_F64, 0.04);
}

#[test]
fn pipeline_order_sensitivity_and_jpeg_transform_exif_e2e() {
    let rose_bytes = load_rose_bytes();
    let rose = rimagemagick::coders::pnm::read_pnm(&rose_bytes).unwrap();

    // Order sensitivity: resize then flip vs flip then resize (identical dimensions, order-dependent)
    let r_then_f =
        flip_image(&resize_image_geometry(&rose, "50%", FilterType::Lanczos, 1.0).unwrap())
            .unwrap();
    let f_then_r =
        resize_image_geometry(&flip_image(&rose).unwrap(), "50%", FilterType::Lanczos, 1.0)
            .unwrap();
    assert_images_near(&r_then_f, &f_then_r, 2.0, 1e-4);

    // Crop + repage + rotate 90
    let mut cropped = crop_image(&rose, "30x20+5+5", GravityType::NorthWest).unwrap();
    cropped.reset_page();
    let rotated = integral_rotate_image(&cropped, 90).unwrap();
    assert_eq!((rotated.width(), rotated.height()), (20, 30));

    // End-to-end: JPEG with EXIF Orientation=6 -> AutoOrient -> Crop -> Resize -> Rotate -> JPEG + EXIF sync
    let mut src = make_coord_grid(70, 46).unwrap();
    src.set_orientation(Orientation::RightTop);
    // Build minimal LE EXIF profile with 70x46 & Orientation=6
    let mut tiff = Vec::new();
    tiff.extend_from_slice(b"II");
    tiff.extend_from_slice(&42u16.to_le_bytes());
    tiff.extend_from_slice(&8u32.to_le_bytes());
    let exif_ifd = 8 + 2 + 4 * 12 + 4;
    tiff.extend_from_slice(&4u16.to_le_bytes());
    let push_e = |buf: &mut Vec<u8>, tag: u16, fmt: u16, val: u32| {
        buf.extend_from_slice(&tag.to_le_bytes());
        buf.extend_from_slice(&fmt.to_le_bytes());
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&val.to_le_bytes());
    };
    push_e(&mut tiff, 0x0100, 3, 70);
    push_e(&mut tiff, 0x0101, 3, 46);
    push_e(&mut tiff, 0x0112, 3, 6);
    push_e(&mut tiff, 0x8769, 4, exif_ifd as u32);
    tiff.extend_from_slice(&0u32.to_le_bytes());
    tiff.extend_from_slice(&2u16.to_le_bytes());
    push_e(&mut tiff, 0xa002, 4, 70);
    push_e(&mut tiff, 0xa003, 4, 46);
    tiff.extend_from_slice(&0u32.to_le_bytes());
    let mut exif_prof = b"Exif\0\0".to_vec();
    exif_prof.extend_from_slice(&tiff);
    src.set_profile("exif", exif_prof);

    let in_jpg = write_jpeg(&src, &JpegWriteOptions::default()).unwrap();
    let decoded = read_jpeg(&in_jpg, &JpegReadOptions::default()).unwrap();
    assert_eq!(decoded.orientation(), Orientation::RightTop);

    let oriented = auto_orient_image(&decoded).unwrap();
    assert_eq!((oriented.width(), oriented.height()), (46, 70));
    assert_eq!(oriented.orientation(), Orientation::TopLeft);

    let cropped = crop_image(&oriented, "40x60+2+4", GravityType::NorthWest).unwrap();
    let resized = resize_image_geometry(&cropped, "50%", FilterType::Lanczos, 1.0).unwrap();
    let final_img = rotate_image(&resized, 90.0).unwrap();
    assert_eq!((final_img.width(), final_img.height()), (30, 20));

    let out_jpg = write_jpeg(&final_img, &JpegWriteOptions::default()).unwrap();
    let final_decoded = read_jpeg(&out_jpg, &JpegReadOptions::default()).unwrap();
    assert_eq!((final_decoded.width(), final_decoded.height()), (30, 20));
    assert_eq!(final_decoded.orientation(), Orientation::TopLeft);

    let out_exif = final_decoded.profile("exif").unwrap();
    let parsed = exif::parse(out_exif).unwrap();
    assert_eq!(
        parsed.value_u32(out_exif, parsed.find(0x0100).unwrap()),
        Some(30)
    );
    assert_eq!(
        parsed.value_u32(out_exif, parsed.find(0x0101).unwrap()),
        Some(20)
    );
    assert_eq!(
        parsed.value_u32(out_exif, parsed.find(0xa002).unwrap()),
        Some(30)
    );
    assert_eq!(
        parsed.value_u32(out_exif, parsed.find(0xa003).unwrap()),
        Some(20)
    );
}
