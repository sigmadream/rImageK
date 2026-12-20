//! Interactive CLI example for testing rimagemagick geometry operations on your own images.
//!
//! Examples:
//!   cargo run --example geometry_cli -- info tests/rose.pnm
//!   cargo run --example geometry_cli -- resize tests/rose.pnm target/out.jpg 320x240 lanczos
//!   cargo run --example geometry_cli -- rotate tests/rose.pnm target/rot.jpg 25
//!   cargo run --example geometry_cli -- crop tests/rose.pnm target/crop.jpg 40x30+10+10
//!   cargo run --example geometry_cli -- perspective tests/rose.pnm target/persp.jpg 15

use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use rimagemagick::coders::{WriteOptions, read_image_from_file, write_image_to_file_by_name};
use rimagemagick::distort::{
    DistortMethod, deskew_image, distort_image, rotate_image, shear_image,
};
use rimagemagick::geometry::GravityType;
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::resize::{FilterType, resize_image_geometry, thumbnail_image};
use rimagemagick::transform::{
    auto_orient_image, crop_image, crop_image_to_tiles, extent_image, flip_image, flop_image,
    integral_rotate_image,
};
use rimagemagick::virtual_pixel::VirtualPixelMethod;

fn print_help() {
    println!(
        "rimagemagick Beta Geometry CLI\n\
         \n\
         Usage:\n\
           cargo run --example geometry_cli -- <command> [args...]\n\
         \n\
         Commands:\n\
           info <input>\n\
               Print image dimensions, colorspace, channels, orientation, and profiles.\n\
           resize <input> <output> <geometry> [filter]\n\
               Resize using ImageMagick geometry (e.g. 800x600, 50%, 400x400^, 800x600!).\n\
               Filters: lanczos (default), mitchell, catrom, triangle, box, point, cubic.\n\
           thumbnail <input> <output> <width> [height]\n\
               Fast thumbnail generation (defaults height = width).\n\
           crop <input> <output> <geometry>\n\
               Lossless crop (e.g. 120x80+10+10).\n\
           extent <input> <output> <geometry> [gravity]\n\
               Pad/crop canvas to <geometry>. Gravity: center (default), northwest, north,\n\
               northeast, west, east, southwest, south, southeast.\n\
           rotate <input> <output> <degrees>\n\
               Rotate by any angle (uses lossless fast-path for 0/90/180/270).\n\
           flip <input> <output>\n\
               Vertical flip (top-bottom).\n\
           flop <input> <output>\n\
               Horizontal mirror (left-right).\n\
           auto-orient <input> <output>\n\
               Apply EXIF orientation and normalize to TopLeft.\n\
           shear <input> <output> <x_deg> <y_deg>\n\
               Shear image horizontally and vertically.\n\
           deskew <input> <output>\n\
               Automatically detect and straighten slight tilt.\n\
           perspective <input> <output> [top_inset_pct]\n\
               Apply 4-point keystone perspective warp (default inset: 15%).\n\
           tiles <input> <output_dir> <percent_spec>\n\
               Split image into tiles (e.g. 50%x50% for a 2x2 grid).\n\
         \n\
         Supported formats: JPEG (.jpg, .jpeg) and PNM (.pnm, .ppm, .pgm, .pbm)"
    );
}

fn parse_filter(name: &str) -> Result<FilterType, String> {
    match name.to_ascii_lowercase().as_str() {
        "lanczos" => Ok(FilterType::Lanczos),
        "mitchell" => Ok(FilterType::Mitchell),
        "catrom" => Ok(FilterType::Catrom),
        "triangle" => Ok(FilterType::Triangle),
        "box" => Ok(FilterType::Box),
        "point" | "nearest" => Ok(FilterType::Point),
        "cubic" => Ok(FilterType::Cubic),
        other => Err(format!(
            "unknown filter '{other}' (expected: lanczos, mitchell, catrom, triangle, box, point, cubic)"
        )),
    }
}

fn parse_gravity(name: &str) -> Result<GravityType, String> {
    match name.to_ascii_lowercase().as_str() {
        "center" => Ok(GravityType::Center),
        "northwest" | "nw" => Ok(GravityType::NorthWest),
        "north" | "n" => Ok(GravityType::North),
        "northeast" | "ne" => Ok(GravityType::NorthEast),
        "west" | "w" => Ok(GravityType::West),
        "east" | "e" => Ok(GravityType::East),
        "southwest" | "sw" => Ok(GravityType::SouthWest),
        "south" | "s" => Ok(GravityType::South),
        "southeast" | "se" => Ok(GravityType::SouthEast),
        other => Err(format!("unknown gravity '{other}'")),
    }
}

fn ensure_parent_dir(path: &str) -> Result<(), Box<dyn std::error::Error>> {
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" {
        print_help();
        return Ok(());
    }

    let write_opts = WriteOptions {
        quality: Some(92),
        ..WriteOptions::default()
    };

    let cmd = args[0].as_str();
    match cmd {
        "info" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let img = read_image_from_file(input)?;
            println!("File        : {input}");
            println!("Dimensions  : {}x{}", img.width(), img.height());
            println!("Colorspace  : {:?}", img.colorspace());
            println!(
                "Channels    : {} (alpha: {})",
                img.channels(),
                img.has_alpha()
            );
            println!("Orientation : {:?}", img.orientation());
            println!(
                "Profiles    : {}",
                if img.profiles().is_empty() {
                    "none".to_string()
                } else {
                    img.profiles()
                        .keys()
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                }
            );
        }
        "resize" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let geom = args.get(3).ok_or("missing <geometry>")?;
            let filter = match args.get(4) {
                Some(f) => parse_filter(f)?,
                None => FilterType::Lanczos,
            };
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = resize_image_geometry(&img, geom, filter, 1.0)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Resized {}x{} -> {}x{} ({geom}, {filter:?}) in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "thumbnail" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let w: usize = args.get(3).ok_or("missing <width>")?.parse()?;
            let h: usize = match args.get(4) {
                Some(v) => v.parse()?,
                None => w,
            };
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = thumbnail_image(&img, w, h)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Thumbnail {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "crop" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let geom = args.get(3).ok_or("missing <geometry>")?;
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = crop_image(&img, geom, GravityType::Center)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Cropped {}x{} -> {}x{} ({geom}) in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "extent" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let geom = args.get(3).ok_or("missing <geometry>")?;
            let gravity = match args.get(4) {
                Some(g) => parse_gravity(g)?,
                None => GravityType::Center,
            };
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = extent_image(&img, geom, gravity)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Extended {}x{} -> {}x{} ({geom}, {gravity:?}) in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "rotate" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let degrees: f64 = args.get(3).ok_or("missing <degrees>")?.parse()?;
            let mut img = read_image_from_file(input)?;
            img.set_background_color([QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE]);
            img.set_virtual_pixel_method(VirtualPixelMethod::Background);
            let t = Instant::now();
            let rounded = degrees.rem_euclid(360.0);
            let out = if (rounded - 0.0).abs() < 1e-9 {
                img.clone()
            } else if (rounded - 90.0).abs() < 1e-9
                || (rounded - 180.0).abs() < 1e-9
                || (rounded - 270.0).abs() < 1e-9
            {
                integral_rotate_image(&img, rounded.round() as isize)?
            } else {
                rotate_image(&img, degrees)?
            };
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Rotated {degrees} deg: {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "flip" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = flip_image(&img)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Flipped {}x{} in {:.2} ms -> {output}",
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "flop" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = flop_image(&img)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Flopped {}x{} in {:.2} ms -> {output}",
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "auto-orient" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let img = read_image_from_file(input)?;
            let t = Instant::now();
            let out = auto_orient_image(&img)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Auto-oriented ({:?} -> {:?}) {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.orientation(),
                out.orientation(),
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "shear" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let x_deg: f64 = args.get(3).ok_or("missing <x_deg>")?.parse()?;
            let y_deg: f64 = args.get(4).ok_or("missing <y_deg>")?.parse()?;
            let mut img = read_image_from_file(input)?;
            img.set_virtual_pixel_method(VirtualPixelMethod::Edge);
            let t = Instant::now();
            let out = shear_image(&img, x_deg, y_deg)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Sheared ({x_deg}, {y_deg} deg) {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "deskew" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let mut img = read_image_from_file(input)?;
            img.set_virtual_pixel_method(VirtualPixelMethod::Edge);
            let t = Instant::now();
            let out = deskew_image(&img)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Deskewed {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "perspective" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let output = args.get(2).ok_or("missing <output>")?;
            let inset_pct: f64 = match args.get(3) {
                Some(v) => v.parse()?,
                None => 15.0,
            };
            let mut img = read_image_from_file(input)?;
            img.set_background_color([0.0, 0.0, 0.0, QUANTUM_RANGE]);
            img.set_virtual_pixel_method(VirtualPixelMethod::Background);
            let w = img.width() as f64;
            let h = img.height() as f64;
            let inset = w * (inset_pct / 100.0);
            #[rustfmt::skip]
            let pts = [
                0.0, 0.0, inset, 0.0,
                w,   0.0, w - inset, 0.0,
                0.0, h,   0.0, h,
                w,   h,   w,   h,
            ];
            let t = Instant::now();
            let out = distort_image(&img, DistortMethod::Perspective, &pts, false)?;
            ensure_parent_dir(output)?;
            write_image_to_file_by_name(&out, output, &write_opts)?;
            println!(
                "Perspective (top inset {inset_pct}%) {}x{} -> {}x{} in {:.2} ms -> {output}",
                img.width(),
                img.height(),
                out.width(),
                out.height(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        "tiles" => {
            let input = args.get(1).ok_or("missing <input>")?;
            let out_dir = args.get(2).ok_or("missing <output_dir>")?;
            let spec = args.get(3).ok_or("missing <percent_spec> (e.g. 50%x50%)")?;
            let img = read_image_from_file(input)?;
            fs::create_dir_all(out_dir)?;
            let t = Instant::now();
            let tiles = crop_image_to_tiles(&img, spec)?;
            for (idx, tile) in tiles.iter().enumerate() {
                let path = Path::new(out_dir).join(format!("tile_{:02}.jpg", idx + 1));
                write_image_to_file_by_name(tile, &path.to_string_lossy(), &write_opts)?;
            }
            println!(
                "Split {}x{} into {} tiles ({spec}) in {:.2} ms -> {out_dir}/tile_*.jpg",
                img.width(),
                img.height(),
                tiles.len(),
                t.elapsed().as_secs_f64() * 1000.0
            );
        }
        other => {
            return Err(format!("unknown command '{other}'. Run with --help for usage.").into());
        }
    }

    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("Error: {err}");
        process::exit(1);
    }
}
