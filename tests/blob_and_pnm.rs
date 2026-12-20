use std::io::Cursor;

use rimagemagick::blob::{Blob, ImageFormat, detect_format};
use rimagemagick::coders::pnm::{read_pnm, write_pnm};
use rimagemagick::coders::read_image_from_blob;
use rimagemagick::error::Error;
use rimagemagick::image::{Colorspace, Image};
use rimagemagick::quantum::{QUANTUM_RANGE, scale_char_to_quantum};
use rimagemagick::testing::{assert_images_exact, imagemagick_tests_dir};

#[test]
fn magic_bytes_format_detection() {
    assert_eq!(detect_format(b"\xFF\xD8\xFF\xE0"), ImageFormat::Jpeg);
    assert_eq!(detect_format(b"\x89PNG\r\n\x1A\n"), ImageFormat::Png);
    assert_eq!(
        detect_format(b"RIFF\x00\x00\x00\x00WEBP"),
        ImageFormat::WebP
    );
    assert_eq!(detect_format(b"GIF89a"), ImageFormat::Gif);
    assert_eq!(detect_format(b"II*\0"), ImageFormat::Tiff);
    assert_eq!(detect_format(b"MM\0*"), ImageFormat::Tiff);
    assert_eq!(detect_format(b"BM\x00\x00"), ImageFormat::Bmp);
    assert_eq!(detect_format(b"P5\n10 10\n255\n"), ImageFormat::Pgm);
    assert_eq!(detect_format(b"P6\n70 46\n255\n"), ImageFormat::Ppm);
    assert_eq!(detect_format(b"P1 # comment\n"), ImageFormat::Pbm);
    assert_eq!(detect_format(b""), ImageFormat::Unknown);
    assert_eq!(detect_format(b"\xFF\xD8"), ImageFormat::Unknown);
}

#[test]
fn blob_reader_writer_roundtrip() {
    let payload = b"P6\n1 1\n255\n\x10\x20\x30".to_vec();
    let blob = Blob::from_reader(Cursor::new(payload.clone())).unwrap();
    assert_eq!(blob.detect_format(), ImageFormat::Ppm);

    let mut out = Vec::new();
    blob.write_to_writer(&mut out).unwrap();
    assert_eq!(out, payload);

    let img = read_image_from_blob(&blob).unwrap();
    assert_eq!(img.width(), 1);
    assert_eq!(img.height(), 1);
    assert_eq!(
        img.pixel(0, 0).unwrap(),
        &[
            scale_char_to_quantum(0x10),
            scale_char_to_quantum(0x20),
            scale_char_to_quantum(0x30)
        ]
    );
}

#[test]
fn rose_pnm_read_write_exact_match() {
    let rose_path = imagemagick_tests_dir().join("rose.pnm");
    let blob = Blob::from_file(&rose_path).expect("failed to read tests/rose.pnm");
    assert_eq!(blob.detect_format(), ImageFormat::Ppm);

    let img = read_pnm(blob.as_bytes()).expect("failed to decode rose.pnm");
    assert_eq!(img.width(), 70);
    assert_eq!(img.height(), 46);
    assert_eq!(img.colorspace(), Colorspace::SRgb);
    assert_eq!(img.channels(), 3);

    let encoded_8bit = write_pnm(&img, 255).expect("failed to encode rose.pnm as 8-bit P6");
    let decoded_8bit = read_pnm(&encoded_8bit).expect("failed to re-decode 8-bit rose.pnm");
    assert_images_exact(&decoded_8bit, &img);

    let encoded_16bit = write_pnm(&img, 65535).expect("failed to encode rose.pnm as 16-bit P6");
    let decoded_16bit = read_pnm(&encoded_16bit).expect("failed to re-decode 16-bit rose.pnm");
    assert_images_exact(&decoded_16bit, &img);
}

#[test]
fn pnm_variants_and_corrupt_inputs() {
    let p2 = b"P2\n# comment line\n2 1\n255\n0 255\n";
    let g = read_pnm(p2).unwrap();
    assert_eq!(g.colorspace(), Colorspace::Gray);
    assert_eq!(g.pixel(0, 0).unwrap(), &[0.0]);
    assert_eq!(g.pixel(1, 0).unwrap(), &[QUANTUM_RANGE]);

    let p3 = b"P3\n1 1\n255\n10 20 30\n";
    let rgb = read_pnm(p3).unwrap();
    assert_eq!(
        rgb.pixel(0, 0).unwrap(),
        &[
            scale_char_to_quantum(10),
            scale_char_to_quantum(20),
            scale_char_to_quantum(30)
        ]
    );

    let mut gray16 = Image::new(2, 2, Colorspace::Gray, false).unwrap();
    gray16.set_pixel(0, 0, &[0.0]).unwrap();
    gray16.set_pixel(1, 0, &[12345.0]).unwrap();
    gray16.set_pixel(0, 1, &[54321.0]).unwrap();
    gray16.set_pixel(1, 1, &[65535.0]).unwrap();
    let p5_16 = write_pnm(&gray16, 65535).unwrap();
    let decoded = read_pnm(&p5_16).unwrap();
    assert_images_exact(&decoded, &gray16);

    assert!(matches!(read_pnm(b""), Err(Error::CorruptImage(_))));
    assert!(matches!(
        read_pnm(b"P6\n10 10\n255\nshort"),
        Err(Error::CorruptImage(_))
    ));
    assert!(matches!(
        read_pnm(b"P6\n0 10\n255\n"),
        Err(Error::InvalidDimensions {
            width: 0,
            height: 10
        })
    ));
    assert!(matches!(
        read_pnm(b"P9\n1 1\n255\n"),
        Err(Error::UnsupportedFormat(_))
    ));
}
