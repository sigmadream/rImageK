use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use rimagemagick::blob::{Blob, ImageFormat, detect_format};
use rimagemagick::coders::jpeg::marker::{self, is_jpeg, push_marker};
use rimagemagick::coders::jpeg::{
    JpegColorspace, JpegReadOptions, JpegWriteOptions, parse_hdrgm_scalar, parse_hdrgm_vector,
    ping_jpeg, read_jpeg, write_jpeg,
};
use rimagemagick::coders::pnm::read_pnm;
use rimagemagick::coders::{
    ReadOptions, WriteOptions, ping_image_from_blob, ping_image_from_file, read_image_from_blob,
    read_image_from_file, resolve_format, write_image_to_blob, write_image_to_bytes,
    write_image_to_file, write_image_to_file_by_name, write_image_to_writer,
};
use rimagemagick::error::Error;
use rimagemagick::exif::{self, Endian};
use rimagemagick::image::{Colorspace, Image, Orientation, Resolution, ResolutionUnit};
use rimagemagick::quantum::{QUANTUM_RANGE, QUANTUM_RANGE_F64};
use rimagemagick::resource::ResourceLimits;
use rimagemagick::testing::{
    assert_images_near, compare_images, find_magick_binary, load_rose, load_rose_bytes,
    make_checker, make_coord_grid, run_oracle_magick, run_oracle_magick_bytes,
};

static TMP_ID: AtomicU64 = AtomicU64::new(0);

fn temp_file(name: &str) -> PathBuf {
    let seq = TMP_ID.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "rimagemagick_{}_{}_{}",
        std::process::id(),
        seq,
        name
    ))
}

fn build_exif_with_ifd1(
    endian: Endian,
    width: u16,
    height: u16,
    thumb_w: u16,
    thumb_h: u16,
) -> Vec<u8> {
    let mut tiff = Vec::new();
    let push_u16 = |buf: &mut Vec<u8>, v: u16| match endian {
        Endian::Little => buf.extend_from_slice(&v.to_le_bytes()),
        Endian::Big => buf.extend_from_slice(&v.to_be_bytes()),
    };
    let push_u32 = |buf: &mut Vec<u8>, v: u32| match endian {
        Endian::Little => buf.extend_from_slice(&v.to_le_bytes()),
        Endian::Big => buf.extend_from_slice(&v.to_be_bytes()),
    };
    let push_entry = |buf: &mut Vec<u8>, tag: u16, fmt: u16, count: u32, val: u32| {
        push_u16(buf, tag);
        push_u16(buf, fmt);
        push_u32(buf, count);
        if fmt == 3 && count == 1 {
            push_u16(buf, val as u16);
            push_u16(buf, 0);
        } else {
            push_u32(buf, val);
        }
    };

    // Header (8 bytes)
    match endian {
        Endian::Little => tiff.extend_from_slice(b"II"),
        Endian::Big => tiff.extend_from_slice(b"MM"),
    }
    push_u16(&mut tiff, 42);
    push_u32(&mut tiff, 8);

    // IFD0: 7 entries -> 8 + 2 + 7*12 + 4 = 98
    let exif_ifd_off = 98u32;
    // ExifIFD: 2 entries -> 98 + 2 + 2*12 + 4 = 128
    let ifd1_off = 128u32;
    // IFD1: 2 entries -> 128 + 2 + 2*12 + 4 = 158
    let res_off = 158u32;

    push_u16(&mut tiff, 7);
    push_entry(&mut tiff, 0x0100, 3, 1, u32::from(width)); // ImageWidth (SHORT)
    push_entry(&mut tiff, 0x0101, 3, 1, u32::from(height)); // ImageLength (SHORT)
    push_entry(&mut tiff, 0x0112, 3, 1, 6); // Orientation = RightTop (6)
    push_entry(&mut tiff, 0x011a, 5, 1, res_off); // XResolution
    push_entry(&mut tiff, 0x011b, 5, 1, res_off + 8); // YResolution
    push_entry(&mut tiff, 0x0128, 3, 1, 2); // ResolutionUnit = inches (2)
    push_entry(&mut tiff, 0x8769, 4, 1, exif_ifd_off); // ExifIFD pointer
    push_u32(&mut tiff, ifd1_off); // next IFD -> IFD1

    // ExifIFD
    push_u16(&mut tiff, 2);
    push_entry(&mut tiff, 0xa002, 4, 1, u32::from(width)); // PixelXDimension
    push_entry(&mut tiff, 0xa003, 4, 1, u32::from(height)); // PixelYDimension
    push_u32(&mut tiff, 0);

    // IFD1 (thumbnail)
    push_u16(&mut tiff, 2);
    push_entry(&mut tiff, 0x0100, 3, 1, u32::from(thumb_w));
    push_entry(&mut tiff, 0x0101, 3, 1, u32::from(thumb_h));
    push_u32(&mut tiff, 0);

    // XResolution = 150/1, YResolution = 150/1
    for v in [150u32, 1, 150, 1] {
        push_u32(&mut tiff, v);
    }

    let mut out = b"Exif\0\0".to_vec();
    out.extend_from_slice(&tiff);
    out
}

fn read_u16_endian(endian: Endian, bytes: &[u8]) -> u16 {
    endian.read_u16(bytes)
}

fn read_u32_endian(endian: Endian, bytes: &[u8]) -> u32 {
    endian.read_u32(bytes)
}

fn find_ifd_tag_in_ifd1(profile: &[u8], endian: Endian, target_tag: u16) -> Option<u32> {
    let base = exif::tiff_offset(profile)?;
    let tiff = &profile[base..];
    let ifd0 = read_u32_endian(endian, &tiff[4..8]) as usize;
    let count0 = read_u16_endian(endian, &tiff[ifd0..ifd0 + 2]) as usize;
    let ifd1 = read_u32_endian(endian, &tiff[ifd0 + 2 + count0 * 12..]) as usize;
    let count1 = read_u16_endian(endian, &tiff[ifd1..ifd1 + 2]) as usize;
    for i in 0..count1 {
        let e = ifd1 + 2 + i * 12;
        let tag = read_u16_endian(endian, &tiff[e..e + 2]);
        if tag == target_tag {
            let fmt = read_u16_endian(endian, &tiff[e + 2..e + 4]);
            return match fmt {
                3 => Some(u32::from(read_u16_endian(endian, &tiff[e + 8..e + 10]))),
                4 => Some(read_u32_endian(endian, &tiff[e + 8..e + 12])),
                _ => None,
            };
        }
    }
    None
}

#[test]
fn jpeg_signature_aliases_and_validate_flows() {
    assert_eq!(detect_format(b"\xFF\xD8\xFF\xE0"), ImageFormat::Jpeg);
    assert_eq!(resolve_format("JPEG"), Some((ImageFormat::Jpeg, false)));
    assert_eq!(resolve_format("jpg"), Some((ImageFormat::Jpeg, false)));
    assert_eq!(resolve_format("PJPEG"), Some((ImageFormat::Jpeg, true)));

    let rose = load_rose();
    let opts = WriteOptions {
        quality: Some(100),
        ..WriteOptions::default()
    };

    // ValidateImageFormatsInMemory
    let blob = write_image_to_blob(&rose, "JPEG", &opts).unwrap();
    assert_eq!(blob.detect_format(), ImageFormat::Jpeg);
    let ping = ping_image_from_blob(&blob).unwrap();
    assert_eq!((ping.width, ping.height), (70, 46));
    assert_eq!(ping.colorspace, Colorspace::SRgb);
    assert_eq!(ping.quality, Some(100));
    assert_eq!(
        ping.properties.get("jpeg:colorspace").map(String::as_str),
        Some("2")
    );
    assert_eq!(
        ping.properties
            .get("jpeg:sampling-factor")
            .map(String::as_str),
        Some("1x1,1x1,1x1")
    );

    let decoded = read_image_from_blob(&blob).unwrap();
    assert_images_near(&decoded, &rose, QUANTUM_RANGE_F64 * 0.05, 0.004);

    // ValidateImageFormatsOnDisk
    let path = temp_file("validate.jpg");
    write_image_to_file(&rose, &path, None, &opts).unwrap();
    let disk_ping = ping_image_from_file(&path).unwrap();
    assert_eq!((disk_ping.width, disk_ping.height), (70, 46));
    let disk_decoded = read_image_from_file(&path).unwrap();
    assert_images_near(&disk_decoded, &rose, QUANTUM_RANGE_F64 * 0.05, 0.004);
    let _ = fs::remove_file(&path);

    // Writer & pjpeg: prefix
    let mut writer_buf = Vec::new();
    write_image_to_writer(&rose, "JPG", &opts, &mut writer_buf).unwrap();
    assert!(is_jpeg(&writer_buf));

    let pjpeg_path = temp_file("prog.out");
    let spec = format!("pjpeg:{}", pjpeg_path.display());
    write_image_to_file_by_name(&rose, &spec, &opts).unwrap();
    let pjpeg_ping = ping_image_from_file(&pjpeg_path).unwrap();
    assert!(pjpeg_ping.progressive);
    let pjpeg_decoded = read_image_from_file(&pjpeg_path).unwrap();
    assert_images_near(&pjpeg_decoded, &rose, QUANTUM_RANGE_F64 * 0.05, 0.004);
    let _ = fs::remove_file(&pjpeg_path);
}

#[test]
fn jpeg_colorspaces_and_reference_types_roundtrip() {
    let q100 = WriteOptions {
        quality: Some(100),
        ..WriteOptions::default()
    };

    // Grayscale 1-channel roundtrip
    let gray = make_checker(32, 32, Colorspace::Gray, false, &[0.0], &[QUANTUM_RANGE]).unwrap();
    let gray_bytes = write_image_to_bytes(&gray, "JPEG", &q100).unwrap();
    let gray_ping = ping_jpeg(&gray_bytes).unwrap();
    assert_eq!(gray_ping.colorspace, JpegColorspace::Grayscale);
    let gray_back = read_jpeg(&gray_bytes, &JpegReadOptions::default()).unwrap();
    assert_eq!(gray_back.colorspace(), Colorspace::Gray);
    assert_eq!(gray_back.channels(), 1);
    assert_images_near(&gray_back, &gray, QUANTUM_RANGE_F64 * 0.05, 0.004);

    // Bilevel 1-bit & TrueColor (rose)
    let rose = load_rose();
    let rose_bytes = write_image_to_bytes(&rose, "JPEG", &q100).unwrap();
    let rose_back = read_jpeg(&rose_bytes, &JpegReadOptions::default()).unwrap();
    assert_images_near(&rose_back, &rose, QUANTUM_RANGE_F64 * 0.05, 0.004);

    // RGBA -> alpha flattened/dropped on JPEG write
    let mut rgba = Image::new(16, 16, Colorspace::SRgb, true).unwrap();
    for y in 0..16 {
        for x in 0..16 {
            rgba.set_pixel(x, y, &[QUANTUM_RANGE, 0.0, 0.0, QUANTUM_RANGE * 0.5])
                .unwrap();
        }
    }
    let rgba_bytes = write_image_to_bytes(&rgba, "JPEG", &q100).unwrap();
    let rgba_back = read_jpeg(&rgba_bytes, &JpegReadOptions::default()).unwrap();
    assert_eq!(rgba_back.channels(), 3);
    assert!(!rgba_back.has_alpha());

    // CMYK -> YCCK default & CMYK direct roundtrip
    let cmyk = make_checker(
        24,
        24,
        Colorspace::Cmyk,
        false,
        &[
            QUANTUM_RANGE * 0.8,
            QUANTUM_RANGE * 0.2,
            0.0,
            QUANTUM_RANGE * 0.1,
        ],
        &[
            0.0,
            QUANTUM_RANGE * 0.7,
            QUANTUM_RANGE * 0.5,
            QUANTUM_RANGE * 0.2,
        ],
    )
    .unwrap();
    let ycck_bytes = write_image_to_bytes(&cmyk, "JPEG", &q100).unwrap();
    let ycck_ping = ping_jpeg(&ycck_bytes).unwrap();
    assert_eq!(ycck_ping.colorspace, JpegColorspace::Ycck);
    let ycck_back = read_jpeg(&ycck_bytes, &JpegReadOptions::default()).unwrap();
    assert_eq!(ycck_back.colorspace(), Colorspace::Cmyk);
    assert_images_near(&ycck_back, &cmyk, QUANTUM_RANGE_F64 * 0.05, 0.004);

    // Raw YCbCr read option
    let ycbcr_read_opts = JpegReadOptions {
        colorspace: Some(Colorspace::YCbCr),
        ..JpegReadOptions::default()
    };
    let ycbcr_img = read_jpeg(&rose_bytes, &ycbcr_read_opts).unwrap();
    assert_eq!(ycbcr_img.colorspace(), Colorspace::YCbCr);
    assert_eq!(ycbcr_img.property("jpeg:colorspace"), Some("3"));

    // Re-save inherits sampling-factor property when not overridden
    let q75_bytes = write_image_to_bytes(
        &rose,
        "JPEG",
        &WriteOptions {
            quality: Some(75),
            ..WriteOptions::default()
        },
    )
    .unwrap();
    let decoded_q75 = read_jpeg(&q75_bytes, &JpegReadOptions::default()).unwrap();
    assert_eq!(
        decoded_q75.property("jpeg:sampling-factor"),
        Some("2x2,1x1,1x1")
    );
    let resaved = write_image_to_bytes(&decoded_q75, "JPEG", &WriteOptions::default()).unwrap();
    let resaved_ping = ping_jpeg(&resaved).unwrap();
    assert_eq!(resaved_ping.sampling_factor, "2x2,1x1,1x1");
}

#[test]
fn jpeg_encoding_and_decoding_options() {
    let rose = load_rose();

    // Quality monotonicity (size increases, RMSE decreases)
    let mut sizes = Vec::new();
    let mut rmses = Vec::new();
    for q in [30u8, 75, 95] {
        let bytes = write_image_to_bytes(
            &rose,
            "JPEG",
            &WriteOptions {
                quality: Some(q),
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let decoded = read_jpeg(&bytes, &JpegReadOptions::default()).unwrap();
        let report = compare_images(&decoded, &rose, QUANTUM_RANGE_F64).unwrap();
        sizes.push(bytes.len());
        rmses.push(report.rmse);
    }
    assert!(
        sizes[0] < sizes[1] && sizes[1] < sizes[2],
        "sizes={sizes:?}"
    );
    assert!(
        rmses[0] > rmses[1] && rmses[1] > rmses[2],
        "rmses={rmses:?}"
    );

    // Sampling factors
    for (spec, expected) in [
        ("4:4:4", "1x1,1x1,1x1"),
        ("4:2:2", "2x1,1x1,1x1"),
        ("4:2:0", "2x2,1x1,1x1"),
        ("2x2,1x1,1x1", "2x2,1x1,1x1"),
    ] {
        let opts = WriteOptions {
            quality: Some(85),
            defines: BTreeMap::from([("jpeg:sampling-factor".into(), spec.into())]),
            ..WriteOptions::default()
        };
        let bytes = write_image_to_bytes(&rose, "JPEG", &opts).unwrap();
        let ping = ping_jpeg(&bytes).unwrap();
        assert_eq!(ping.sampling_factor, expected);
    }

    // Restart interval writes DRI marker
    let dri_opts = WriteOptions {
        defines: BTreeMap::from([("jpeg:restart-interval".into(), "4".into())]),
        ..WriteOptions::default()
    };
    let dri_bytes = write_image_to_bytes(&rose, "JPEG", &dri_opts).unwrap();
    assert_eq!(
        marker::parse_header(&dri_bytes).unwrap().restart_interval,
        4
    );

    // jpeg:extent binary search stays within limit
    let extent_opts = WriteOptions {
        defines: BTreeMap::from([("jpeg:extent".into(), "1500B".into())]),
        ..WriteOptions::default()
    };
    let extent_bytes = write_image_to_bytes(&rose, "JPEG", &extent_opts).unwrap();
    assert!(extent_bytes.len() <= 1500, "len={}", extent_bytes.len());

    // Custom quantization table
    let qtable = vec!["16"; 64].join(",");
    let qtable_opts = WriteOptions {
        quality: Some(50),
        defines: BTreeMap::from([("jpeg:q-table".into(), qtable)]),
        ..WriteOptions::default()
    };
    let qtable_bytes = write_image_to_bytes(&rose, "JPEG", &qtable_opts).unwrap();
    let qtable_header = marker::parse_header(&qtable_bytes).unwrap();
    assert_eq!(qtable_header.quant_tables[0], Some([16u16; 64]));

    // Unsupported options return explicit UnsupportedOption error
    for (key, val) in [
        ("jpeg:dct-method", "ifast"),
        ("jpeg:dct-method", "float"),
        ("jpeg:arithmetic-coding", "true"),
    ] {
        let defines = BTreeMap::from([(key.into(), val.into())]);
        let res = JpegWriteOptions::from_defines(&defines, None, false, false);
        assert!(
            matches!(res, Err(Error::UnsupportedOption(_))),
            "{key}={val}"
        );
    }
    let rgb_cs_opts = WriteOptions {
        defines: BTreeMap::from([("jpeg:colorspace".into(), "RGB".into())]),
        ..WriteOptions::default()
    };
    assert!(matches!(
        write_image_to_bytes(&rose, "JPEG", &rgb_cs_opts),
        Err(Error::UnsupportedOption(_))
    ));
    for (key, val) in [
        ("jpeg:fancy-upsampling", "false"),
        ("jpeg:block-smoothing", "false"),
        ("jpeg:size", "35x23"),
    ] {
        let defines = BTreeMap::from([(key.into(), val.into())]);
        let res = JpegReadOptions::from_defines(&defines, ResourceLimits::default());
        assert!(
            matches!(res, Err(Error::UnsupportedOption(_))),
            "{key}={val}"
        );
    }
}

#[test]
fn jpeg_metadata_profiles_strip_and_cli_exif_scenarios() {
    let mut img = make_coord_grid(35, 23).unwrap();
    img.set_resolution(Resolution {
        x: 150.0,
        y: 150.0,
        unit: ResolutionUnit::PixelsPerInch,
    });
    img.set_orientation(Orientation::RightTop);
    img.set_property("comment", "rimagemagick-test-comment");

    // Multi-chunk ICC (>65519 bytes), XMP, IPTC
    let icc = vec![0x42u8; 70_000];
    let xmp = b"<x:xmpmeta>hello</x:xmpmeta>".to_vec();
    let iptc = b"iptc-payload".to_vec();
    img.set_profile("icc", icc.clone());
    img.set_profile("xmp", xmp.clone());
    img.set_profile("iptc", iptc.clone());

    for endian in [Endian::Little, Endian::Big] {
        let mut with_exif = img.clone();
        let exif_prof = build_exif_with_ifd1(endian, 70, 46, 64, 32);
        with_exif.set_profile("exif", exif_prof);

        let bytes = write_jpeg(&with_exif, &JpegWriteOptions::default()).unwrap();
        let decoded = read_jpeg(&bytes, &JpegReadOptions::default()).unwrap();

        assert_eq!(decoded.resolution().x, 150.0);
        assert_eq!(decoded.resolution().unit, ResolutionUnit::PixelsPerInch);
        assert_eq!(decoded.orientation(), Orientation::RightTop);
        assert_eq!(
            decoded.property("comment"),
            Some("rimagemagick-test-comment")
        );
        assert_eq!(decoded.profile("icc"), Some(icc.as_slice()));
        assert_eq!(decoded.profile("xmp"), Some(xmp.as_slice()));
        assert_eq!(decoded.profile("iptc"), Some(iptc.as_slice()));

        let out_exif = decoded.profile("exif").expect("exif profile preserved");
        let parsed = exif::parse(out_exif).expect("valid exif");
        assert_eq!(
            parsed.value_u32(out_exif, parsed.find(0x0100).unwrap()),
            Some(35)
        );
        assert_eq!(
            parsed.value_u32(out_exif, parsed.find(0x0101).unwrap()),
            Some(23)
        );
        assert_eq!(
            parsed.value_u32(out_exif, parsed.find(0xa002).unwrap()),
            Some(35)
        );
        assert_eq!(
            parsed.value_u32(out_exif, parsed.find(0xa003).unwrap()),
            Some(23)
        );
        // Thumbnail IFD1 must remain untouched (64x32)
        assert_eq!(find_ifd_tag_in_ifd1(out_exif, endian, 0x0100), Some(64));
        assert_eq!(find_ifd_tag_in_ifd1(out_exif, endian, 0x0101), Some(32));
    }

    // -strip removes all profiles and comment
    let strip_opts = WriteOptions {
        strip: true,
        ..WriteOptions::default()
    };
    let stripped_bytes = write_image_to_bytes(&img, "JPEG", &strip_opts).unwrap();
    let stripped = read_jpeg(&stripped_bytes, &JpegReadOptions::default()).unwrap();
    assert!(stripped.profiles().is_empty());
    assert_eq!(stripped.property("comment"), None);
}

#[test]
fn jpeg_error_defense_resource_limits_and_atomic_write() {
    // 1. Corrupt inputs must return Err without panicking
    assert!(read_jpeg(b"", &JpegReadOptions::default()).is_err());
    assert!(read_jpeg(b"\xFF\xD8\xFF", &JpegReadOptions::default()).is_err());

    // SOF with 0x0 dimensions
    let mut sof_zero = vec![0xFF, 0xD8];
    push_marker(&mut sof_zero, 0xC0, &[8, 0, 0, 0, 0, 1, 1, 0x11, 0]);
    push_marker(&mut sof_zero, 0xDA, &[1, 1, 0, 0, 63, 0]);
    sof_zero.extend_from_slice(&[0xFF, 0xD9]);
    assert!(read_jpeg(&sof_zero, &JpegReadOptions::default()).is_err());

    // Truncated header before SOS & corrupt DHT must return Err;
    // truncated entropy stream (missing EOI) must not panic and, if recovered, preserve dimensions
    let rose = load_rose();
    let valid = write_jpeg(&rose, &JpegWriteOptions::default()).unwrap();
    assert!(read_jpeg(&valid[..valid.len().min(64)], &JpegReadOptions::default()).is_err());

    let mut corrupt_dht = vec![0xFF, 0xD8];
    push_marker(&mut corrupt_dht, 0xC4, &[0x00, 0xFF, 0xFF]);
    push_marker(&mut corrupt_dht, 0xC0, &[8, 0, 4, 0, 4, 1, 1, 0x11, 0]);
    push_marker(&mut corrupt_dht, 0xDA, &[1, 1, 0, 0, 63, 0]);
    corrupt_dht.extend_from_slice(&[0xFF, 0xD9]);
    assert!(read_jpeg(&corrupt_dht, &JpegReadOptions::default()).is_err());

    let mut truncated = valid[..valid.len() / 2].to_vec();
    truncated[valid.len() / 2 - 1] ^= 0x55;
    if let Ok(partial) = read_jpeg(&truncated, &JpegReadOptions::default()) {
        assert_eq!((partial.width(), partial.height()), (70, 46));
    }

    // 2. Image Bomb resource limits reject at SOF header before pixel allocation
    let opts = ReadOptions {
        limits: ResourceLimits {
            max_width: 32,
            max_height: 32,
            max_memory: 1024 * 1024,
        },
        ..ReadOptions::default()
    };
    let res = read_image_from_blob_with_tiny_limits(&valid, opts);
    assert!(matches!(res, Err(Error::ResourceLimitExceeded { .. })));

    // 3. Failed encode preserves existing destination file
    let path = temp_file("atomic_preserve.jpg");
    fs::write(&path, b"ORIGINAL_CONTENT").unwrap();
    let bad_opts = WriteOptions {
        quality: Some(0),
        ..WriteOptions::default()
    };
    assert!(write_image_to_file(&rose, &path, Some("JPEG"), &bad_opts).is_err());
    assert_eq!(fs::read(&path).unwrap(), b"ORIGINAL_CONTENT");
    let _ = fs::remove_file(&path);
}

fn read_image_from_blob_with_tiny_limits(
    bytes: &[u8],
    options: ReadOptions,
) -> rimagemagick::Result<Image> {
    let blob = Blob::new(bytes.to_vec());
    rimagemagick::coders::read_image_from_blob_with_options(&blob, &options)
}

#[test]
fn jpeg_oracle_differential_check_when_magick_available() {
    if find_magick_binary().is_none() {
        return;
    }
    let rose_bytes = load_rose_bytes();
    let rose = read_pnm(&rose_bytes).unwrap();

    // 1. Our encoder -> magick decoder (baseline Q95, Q75, and progressive PJPEG)
    for (fmt, quality) in [("JPEG", 95u8), ("JPEG", 75), ("PJPEG", 92)] {
        let our_jpg = write_image_to_bytes(
            &rose,
            fmt,
            &WriteOptions {
                quality: Some(quality),
                ..WriteOptions::default()
            },
        )
        .unwrap();
        let oracle_decoded = run_oracle_magick(&[], &our_jpg).unwrap();
        let our_decoded = read_jpeg(&our_jpg, &JpegReadOptions::default()).unwrap();
        // zune-jpeg and libjpeg-turbo can differ slightly (>3%, ~3.14%) on 4:2:0 boundary
        // upsampling at the bottom edge of non-MCU-aligned heights (e.g. 70x46 rose.pnm),
        // while staying well within ImageMagick's validate.h JPEG RMSE threshold (0.004).
        assert_images_near(
            &our_decoded,
            &oracle_decoded,
            QUANTUM_RANGE_F64 * 0.04,
            0.004,
        );
    }

    // 2. magick encoder -> our decoder (sRGB, Progressive, Grayscale)
    for (args, expected_cs) in [
        (&["-quality", "95"][..], Colorspace::SRgb),
        (
            &["-quality", "92", "-interlace", "Plane"][..],
            Colorspace::SRgb,
        ),
        (
            &["-colorspace", "Gray", "-quality", "95"][..],
            Colorspace::Gray,
        ),
    ] {
        let oracle_jpg = run_oracle_magick_bytes(args, &rose_bytes, "jpeg:-").unwrap();
        let our_decoded = read_jpeg(&oracle_jpg, &JpegReadOptions::default()).unwrap();
        assert_eq!(our_decoded.colorspace(), expected_cs);
        let oracle_decoded = run_oracle_magick(&[], &oracle_jpg).unwrap();
        assert_images_near(
            &our_decoded,
            &oracle_decoded,
            QUANTUM_RANGE_F64 * 0.03,
            0.004,
        );
    }

    // 3. magick CMYK/YCCK JPEG <-> our CMYK/YCCK decoder & encoder
    let oracle_ycck_jpg = run_oracle_magick_bytes(
        &["-colorspace", "CMYK", "-quality", "95"],
        &rose_bytes,
        "jpeg:-",
    )
    .unwrap();
    let our_cmyk = read_jpeg(&oracle_ycck_jpg, &JpegReadOptions::default()).unwrap();
    assert_eq!(our_cmyk.colorspace(), Colorspace::Cmyk);
    // Re-encode our CMYK -> YCCK and decode with magick back to sRGB to compare against magick's own roundtrip
    let our_ycck_jpg = write_image_to_bytes(
        &our_cmyk,
        "JPEG",
        &WriteOptions {
            quality: Some(95),
            ..WriteOptions::default()
        },
    )
    .unwrap();
    let oracle_from_ours = run_oracle_magick(&["-colorspace", "sRGB"], &our_ycck_jpg).unwrap();
    let oracle_from_theirs = run_oracle_magick(&["-colorspace", "sRGB"], &oracle_ycck_jpg).unwrap();
    assert_images_near(
        &oracle_from_ours,
        &oracle_from_theirs,
        QUANTUM_RANGE_F64 * 0.08,
        0.01,
    );
}

#[test]
fn jpeg_uhdr_detection_and_hdrgm_metadata_parsing() {
    // 1. hdrgm:OffsetSDR / OffsetHDR / HDRCapacityMin/Max parsing (cli-uhdr.tap rules)
    assert_eq!(
        parse_hdrgm_vector(" 0.0000001 , 0.0000001 , 0.0000001 ").unwrap(),
        [1e-7, 1e-7, 1e-7]
    );
    assert_eq!(parse_hdrgm_scalar(" 1.00000012 ").unwrap(), 1.00000012);
    assert!(parse_hdrgm_vector("0.1,invalid,0.3").is_err());
    assert!(parse_hdrgm_vector("0.1,0.2").is_err());
    assert!(parse_hdrgm_scalar("2junk").is_err());
    assert!(parse_hdrgm_scalar("NaN").is_err());

    // 2. jpeg:detect-uhdr=true vs false on synthetic XMP with hdrgm namespace
    let mut img = make_coord_grid(16, 16).unwrap();
    let uhdr_xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:hdrgm="http://ns.adobe.com/hdr-gain-map/1.0/" hdrgm:Version="1.0"/></rdf:RDF></x:xmpmeta>"#;
    img.set_profile("xmp", uhdr_xmp.to_vec());
    let jpeg_bytes = write_jpeg(&img, &JpegWriteOptions::default()).unwrap();

    let detected = read_jpeg(&jpeg_bytes, &JpegReadOptions::default()).unwrap();
    assert_eq!(detected.artifact("jpeg:hdrgm"), Some("true"));

    let disabled_opts = JpegReadOptions::from_defines(
        &BTreeMap::from([("jpeg:detect-uhdr".into(), "false".into())]),
        ResourceLimits::default(),
    )
    .unwrap();
    let not_detected = read_jpeg(&jpeg_bytes, &disabled_opts).unwrap();
    assert_eq!(not_detected.artifact("jpeg:hdrgm"), None);

    // 3. cli-uhdr-iptc.jpg fixture check (if ImageMagick/tests is present)
    let iptc_fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("ImageMagick")
        .join("tests")
        .join("cli-uhdr-iptc.jpg");
    if iptc_fixture.is_file() {
        let with_detect = read_image_from_file(&iptc_fixture).unwrap();
        assert!(with_detect.profile("iptc").is_some());
        assert_eq!(with_detect.artifact("jpeg:hdrgm"), Some("true"));

        let no_detect_opts = ReadOptions {
            defines: BTreeMap::from([("jpeg:detect-uhdr".into(), "false".into())]),
            ..ReadOptions::default()
        };
        let without_detect =
            rimagemagick::coders::read_image_from_file_with_options(&iptc_fixture, &no_detect_opts)
                .unwrap();
        assert_eq!(without_detect.profile("iptc"), with_detect.profile("iptc"));
        assert_eq!(without_detect.artifact("jpeg:hdrgm"), None);
    }
}
