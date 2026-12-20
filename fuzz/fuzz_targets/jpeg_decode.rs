#![no_main]

use libfuzzer_sys::fuzz_target;
use rimagemagick::coders::jpeg::{JpegReadOptions, ping_jpeg_with_options, read_jpeg};
use rimagemagick::exif;
use rimagemagick::image::{Orientation, Resolution};
use rimagemagick::resource::ResourceLimits;

fuzz_target!(|data: &[u8]| {
    let options = JpegReadOptions {
        limits: ResourceLimits {
            max_width: 4096,
            max_height: 4096,
            max_memory: 32 * 1024 * 1024,
        },
        ..JpegReadOptions::default()
    };

    if let Ok(info) = ping_jpeg_with_options(data, &options) {
        if let Some(exif_profile) = info.profiles.get("exif") {
            let mut buf = exif_profile.clone();
            let _ = exif::parse(&buf);
            let _ = exif::sync_exif_profile(
                &mut buf,
                info.width,
                info.height,
                Resolution::default(),
                Orientation::Undefined,
            );
        }
    }

    let _ = read_jpeg(data, &options);
});
