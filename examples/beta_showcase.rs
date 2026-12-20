//! Beta showcase of rimagemagick image geometry operations.
//!
//! Run with default sample (`tests/rose.pnm`):
//!   cargo run --example beta_showcase
//!
//! Or pass your own JPEG / PNM image and output directory:
//!   cargo run --release --example beta_showcase -- path/to/photo.jpg target/my-beta-test

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rimagemagick::coders::{WriteOptions, read_image_from_file, write_image_to_file_by_name};
use rimagemagick::distort::{
    DistortMethod, deskew_image, distort_image, rotate_image, shear_image,
};
use rimagemagick::geometry::GravityType;
use rimagemagick::image::Image;
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::resize::{FilterType, resize_image_geometry, thumbnail_image};
use rimagemagick::transform::{
    auto_orient_image, crop_image, crop_image_to_tiles, extent_image, flop_image,
    integral_rotate_image,
};
use rimagemagick::virtual_pixel::VirtualPixelMethod;

fn print_usage() {
    println!(
        "Usage: cargo run --example beta_showcase [-- <input_image> [output_dir]]\n\
         \n\
         Defaults:\n\
           input_image : tests/rose.pnm\n\
           output_dir  : target/beta-showcase\n\
         \n\
         Supported formats: JPEG (.jpg, .jpeg) and PNM (.pnm, .ppm, .pgm, .pbm)"
    );
}

struct CaseSaver<'a> {
    out_dir: &'a Path,
    write_opts: &'a WriteOptions,
}

impl<'a> CaseSaver<'a> {
    fn save(
        &self,
        index: usize,
        name: &str,
        detail: &str,
        filename: &str,
        img: &Image,
        started: Instant,
    ) -> Result<(), Box<dyn std::error::Error>> {
        let out_path = self.out_dir.join(filename);
        write_image_to_file_by_name(img, &out_path.to_string_lossy(), self.write_opts)?;
        let elapsed_ms = started.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[{index:02}] {name:<28} | {:>4}x{:<4} | {elapsed_ms:>7.2} ms | {detail} -> {}",
            img.width(),
            img.height(),
            out_path.display()
        );
        Ok(())
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        print_usage();
        return Ok(());
    }

    let input_path = args
        .first()
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("tests/rose.pnm"));
    let output_dir = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("target/beta-showcase"));

    fs::create_dir_all(&output_dir)?;

    let src = read_image_from_file(&input_path)?;
    let write_opts = WriteOptions {
        quality: Some(92),
        ..WriteOptions::default()
    };
    let saver = CaseSaver {
        out_dir: &output_dir,
        write_opts: &write_opts,
    };

    println!("=== rimagemagick Beta Geometry Showcase ===");
    println!("Input      : {}", input_path.display());
    println!(
        "Dimensions : {}x{} ({:?}, {} ch, orientation: {:?}, EXIF: {})",
        src.width(),
        src.height(),
        src.colorspace(),
        src.channels(),
        src.orientation(),
        if src.profile("exif").is_some() {
            "yes"
        } else {
            "no"
        }
    );
    println!("Output dir : {}\n", output_dir.display());
    println!(
        "{:<4} {:<28} | {:<9} | {:<10} | Details & Output",
        "Case", "Operation", "Size", "Elapsed"
    );
    println!("{}", "-".repeat(96));

    // 01. EXIF Auto-Orient
    let t = Instant::now();
    let oriented = auto_orient_image(&src)?;
    saver.save(
        1,
        "Auto-Orient (EXIF)",
        "auto_orient_image",
        "01_auto_orient.jpg",
        &oriented,
        t,
    )?;

    // 02. Aspect-Fit Resize (Lanczos)
    let t = Instant::now();
    let fit = resize_image_geometry(&oriented, "320x240", FilterType::Lanczos, 1.0)?;
    saver.save(
        2,
        "Resize Fit (Lanczos)",
        "\"320x240\" aspect fit",
        "02_resize_fit_320x240.jpg",
        &fit,
        t,
    )?;

    // 03. Cover Fill ("200x200^") + Center Crop ("200x200")
    let t = Instant::now();
    let filled = resize_image_geometry(&oriented, "200x200^", FilterType::Lanczos, 1.0)?;
    let square_avatar = crop_image(&filled, "200x200", GravityType::Center)?;
    saver.save(
        3,
        "Cover Fill + Center Crop",
        "\"200x200^\" + Center crop",
        "03_cover_crop_200x200.jpg",
        &square_avatar,
        t,
    )?;

    // 04. Fast Thumbnail
    let t = Instant::now();
    let thumb = thumbnail_image(&oriented, 128, 128)?;
    saver.save(
        4,
        "Fast Thumbnail",
        "thumbnail_image(128, 128)",
        "04_thumbnail_128.jpg",
        &thumb,
        t,
    )?;

    // 05. Lossless 90-deg Rotation & Horizontal Mirror (Flop)
    let t = Instant::now();
    let rot90 = integral_rotate_image(&oriented, 90)?;
    let mirrored = flop_image(&rot90)?;
    saver.save(
        5,
        "Lossless Rot90 + Flop",
        "integral_rotate(90) + flop",
        "05_lossless_rot90_flop.ppm",
        &mirrored,
        t,
    )?;

    // 06. Canvas Framing (Extent with Center Gravity)
    let t = Instant::now();
    let mut framed_src = oriented.clone();
    framed_src.set_background_color([
        QUANTUM_RANGE * 0.12,
        QUANTUM_RANGE * 0.16,
        QUANTUM_RANGE * 0.24,
        QUANTUM_RANGE,
    ]);
    let pad_spec = format!("{}x{}", oriented.width() + 40, oriented.height() + 40);
    let framed = extent_image(&framed_src, &pad_spec, GravityType::Center)?;
    saver.save(
        6,
        "Canvas Extent (Framing)",
        &format!("\"{pad_spec}\" Center"),
        "06_extent_framed.jpg",
        &framed,
        t,
    )?;

    // 07. Tile Splitting (2x2 via "50%x50%")
    let t = Instant::now();
    let tiles = crop_image_to_tiles(&oriented, "50%x50%")?;
    for (idx, tile) in tiles.iter().enumerate() {
        let tile_name = format!("07_tile_{}.jpg", idx + 1);
        write_image_to_file_by_name(
            tile,
            &output_dir.join(&tile_name).to_string_lossy(),
            &write_opts,
        )?;
    }
    if let Some(first) = tiles.first() {
        let elapsed_ms = t.elapsed().as_secs_f64() * 1000.0;
        println!(
            "[{:02}] {:<28} | {:>4}x{:<4} | {elapsed_ms:>7.2} ms | {} tiles (\"50%x50%\") -> {}/07_tile_1..{}.jpg",
            7,
            "Tile Split (2x2)",
            first.width(),
            first.height(),
            tiles.len(),
            output_dir.display(),
            tiles.len()
        );
    }

    // 08. Arbitrary Angle Rotation (+15 deg)
    let t = Instant::now();
    let mut rot_src = oriented.clone();
    rot_src.set_background_color([QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE]);
    rot_src.set_virtual_pixel_method(VirtualPixelMethod::Background);
    let rotated = rotate_image(&rot_src, 15.0)?;
    saver.save(
        8,
        "Arbitrary Rotate (+15 deg)",
        "rotate_image(15.0)",
        "08_rotate_15deg.jpg",
        &rotated,
        t,
    )?;

    // 09. Shear + Deskew Roundtrip
    let t = Instant::now();
    let mut skew_src = oriented.clone();
    skew_src.set_virtual_pixel_method(VirtualPixelMethod::Edge);
    let sheared = shear_image(&skew_src, 6.0, 0.0)?;
    let deskewed = deskew_image(&sheared)?;
    saver.save(
        9,
        "Shear (6 deg) -> Deskew",
        "shear_image + deskew_image",
        "09_shear_deskew.jpg",
        &deskewed,
        t,
    )?;

    // 10. Perspective Keystone Distort (top corners pinched inward by 15%)
    let t = Instant::now();
    let w = oriented.width() as f64;
    let h = oriented.height() as f64;
    let inset = w * 0.15;
    let mut persp_src = oriented.clone();
    persp_src.set_background_color([0.0, 0.0, 0.0, QUANTUM_RANGE]);
    persp_src.set_virtual_pixel_method(VirtualPixelMethod::Background);
    #[rustfmt::skip]
    let control_points = [
        0.0, 0.0,     inset,     0.0,
        w,   0.0,     w - inset, 0.0,
        0.0, h,       0.0,       h,
        w,   h,       w,         h,
    ];
    let perspective = distort_image(
        &persp_src,
        DistortMethod::Perspective,
        &control_points,
        false,
    )?;
    saver.save(
        10,
        "Perspective Keystone",
        "DistortMethod::Perspective",
        "10_perspective.jpg",
        &perspective,
        t,
    )?;

    println!(
        "\nDone! Inspect the generated images in: {}",
        output_dir.display()
    );
    println!("Tip: Try your own image with `cargo run --example geometry_cli -- --help`");
    Ok(())
}
