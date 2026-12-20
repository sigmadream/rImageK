use std::collections::BTreeMap;
use std::fs;
use std::time::{SystemTime, UNIX_EPOCH};

use rimagemagick::coders::jpeg::JpegWriteOptions;
use rimagemagick::coders::uhdr::{
    UhdrImage, UhdrWriteOptions, decode_uhdr, encode_uhdr, write_uhdr_to_file,
};
use rimagemagick::error::Error;
use rimagemagick::geometry::GravityType;
use rimagemagick::image::{Colorspace, Image};
use rimagemagick::quantum::QUANTUM_RANGE_F64;
use rimagemagick::resize::{FilterType, resize_image};
use rimagemagick::testing::{assert_images_exact, assert_images_near, make_resize_filter_pattern};
use rimagemagick::transform::{crop_image, integral_rotate_image};

fn make_uhdr_fixture(w: usize, h: usize, colorspace: Colorspace) -> UhdrImage {
    let base = make_resize_filter_pattern(w, h, colorspace, false).unwrap();
    let gain_map = make_resize_filter_pattern(w, h, Colorspace::Gray, false).unwrap();
    UhdrImage { base, gain_map }
}

fn temp_file_path(name: &str) -> std::path::PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "rimagemagick_{name}_{}_{nanos}.jpg",
        std::process::id()
    ))
}

#[test]
fn uhdr_encoder_rejects_invalid_gainmap_quality_and_preserves_existing_file() {
    let defines = BTreeMap::from([("uhdr:gainmap-quality".to_string(), "101".to_string())]);
    assert!(matches!(
        UhdrWriteOptions::from_defines(&defines, Some(90), false),
        Err(Error::InvalidArgument(_))
    ));
    assert!(matches!(
        JpegWriteOptions::from_defines(&defines, Some(90), false, false),
        Err(Error::InvalidArgument(_))
    ));

    let zero_defines = BTreeMap::from([("uhdr:gainmap-quality".to_string(), "0".to_string())]);
    assert!(matches!(
        UhdrWriteOptions::from_defines(&zero_defines, Some(90), false),
        Err(Error::InvalidArgument(_))
    ));

    let target = temp_file_path("uhdr_preserve_existing");
    let sentinel = b"existing-file-sentinel-bytes";
    fs::write(&target, sentinel).unwrap();

    let uhdr = make_uhdr_fixture(32, 24, Colorspace::SRgb);
    let invalid_opts = UhdrWriteOptions {
        quality: 90,
        gainmap_quality: 101,
        strip: false,
    };
    let res = write_uhdr_to_file(&uhdr, &target, &invalid_opts);
    assert!(matches!(res, Err(Error::InvalidArgument(_))));

    let after = fs::read(&target).unwrap();
    assert_eq!(after.as_slice(), sentinel);
    let _ = fs::remove_file(&target);
}

#[test]
fn uhdr_grayscale_roundtrip_preserves_colorspace_and_hdrgm_marker() {
    let mut base = Image::new(48, 32, Colorspace::Gray, false).unwrap();
    let mut gain_map = Image::new(48, 32, Colorspace::Gray, false).unwrap();
    for y in 0..32 {
        for x in 0..48 {
            let v = ((x * 5 + y * 7) % 256) as f32 * 257.0;
            let gm = ((x * 3 + y * 9) % 256) as f32 * 257.0;
            base.set_pixel(x, y, &[v]).unwrap();
            gain_map.set_pixel(x, y, &[gm]).unwrap();
        }
    }
    let uhdr = UhdrImage { base, gain_map };

    let encoded = encode_uhdr(
        &uhdr,
        &UhdrWriteOptions {
            quality: 95,
            gainmap_quality: 95,
            strip: false,
        },
    )
    .unwrap();
    let decoded = decode_uhdr(&encoded).unwrap();

    assert_eq!(decoded.base.colorspace(), Colorspace::Gray);
    assert_eq!(decoded.gain_map.colorspace(), Colorspace::Gray);
    assert_eq!(decoded.base.artifact("jpeg:hdrgm"), Some("true"));
    assert_images_near(&decoded.base, &uhdr.base, QUANTUM_RANGE_F64 * 0.05, 0.008);
    assert_images_near(
        &decoded.gain_map,
        &uhdr.gain_map,
        QUANTUM_RANGE_F64 * 0.05,
        0.008,
    );
}

#[test]
fn uhdr_geometry_replay_crop_rotate90_filter_resize_exact_match() {
    let uhdr = make_uhdr_fixture(64, 48, Colorspace::SRgb);

    let replayed = uhdr
        .crop("40x32+8+4", GravityType::NorthWest)
        .unwrap()
        .rotate90(90)
        .unwrap()
        .resize_with_filter(20, 25, FilterType::Lanczos, 1.0)
        .unwrap();

    let direct_base = resize_image(
        &integral_rotate_image(
            &crop_image(&uhdr.base, "40x32+8+4", GravityType::NorthWest).unwrap(),
            90,
        )
        .unwrap(),
        20,
        25,
        FilterType::Lanczos,
        1.0,
    )
    .unwrap();

    let direct_gain_map = resize_image(
        &integral_rotate_image(
            &crop_image(&uhdr.gain_map, "40x32+8+4", GravityType::NorthWest).unwrap(),
            90,
        )
        .unwrap(),
        20,
        25,
        FilterType::Lanczos,
        1.0,
    )
    .unwrap();

    assert_images_exact(&replayed.base, &direct_base);
    assert_images_exact(&replayed.gain_map, &direct_gain_map);
}
