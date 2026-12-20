use rimagemagick::geometry::GravityType;
use rimagemagick::image::{Colorspace, Image, Orientation, Rectangle};
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::testing::{
    assert_images_exact, find_magick_binary, load_rose_bytes, make_coord_grid, make_solid,
    run_oracle_magick,
};
use rimagemagick::transform::{
    auto_orient_image, chop_image, crop_image, crop_image_to_tiles, excerpt_image, extent_image,
    flip_image, flop_image, integral_rotate_image, roll_image, roll_image_geometry, shave_image,
    splice_image, transpose_image, transverse_image, trim_image,
};

#[test]
fn flip_flop_transpose_transverse_and_integral_rotate_invariants() {
    for (w, h) in [(4usize, 4usize), (2, 3), (3, 5)] {
        let grid = make_coord_grid(w, h).unwrap();

        let ff = flip_image(&flip_image(&grid).unwrap()).unwrap();
        assert_images_exact(&ff, &grid);

        let flfl = flop_image(&flop_image(&grid).unwrap()).unwrap();
        assert_images_exact(&flfl, &grid);

        let tr = transpose_image(&grid).unwrap();
        assert_eq!((tr.width(), tr.height()), (h, w));
        assert_images_exact(&transpose_image(&tr).unwrap(), &grid);

        let tv = transverse_image(&grid).unwrap();
        assert_eq!((tv.width(), tv.height()), (h, w));
        assert_images_exact(&transverse_image(&tv).unwrap(), &grid);

        let r90 = integral_rotate_image(&grid, 90).unwrap();
        assert_eq!((r90.width(), r90.height()), (h, w));
        let r180 = integral_rotate_image(&r90, 90).unwrap();
        let r270 = integral_rotate_image(&r180, 90).unwrap();
        let r360 = integral_rotate_image(&r270, 90).unwrap();
        assert_images_exact(&r360, &grid);

        let flip_flop = flip_image(&flop_image(&grid).unwrap()).unwrap();
        assert_images_exact(&r180, &flip_flop);
        assert_images_exact(&integral_rotate_image(&grid, -90).unwrap(), &r270);
        assert_images_exact(&integral_rotate_image(&grid, 450).unwrap(), &r90);
    }

    let grid = make_coord_grid(4, 4).unwrap();
    assert!(integral_rotate_image(&grid, 45).is_err());
}

#[test]
fn auto_orient_restores_all_eight_exif_orientations() {
    let canonical = make_coord_grid(3, 5).unwrap();
    // Construct each EXIF orientation by applying the inverse transform to canonical
    let cases: Vec<(Orientation, Image)> = vec![
        (Orientation::TopLeft, canonical.clone()),
        (Orientation::TopRight, flop_image(&canonical).unwrap()),
        (
            Orientation::BottomRight,
            integral_rotate_image(&canonical, 180).unwrap(),
        ),
        (Orientation::BottomLeft, flip_image(&canonical).unwrap()),
        (Orientation::LeftTop, transpose_image(&canonical).unwrap()),
        (
            Orientation::RightTop,
            integral_rotate_image(&canonical, 270).unwrap(),
        ),
        (
            Orientation::RightBottom,
            transverse_image(&canonical).unwrap(),
        ),
        (
            Orientation::LeftBottom,
            integral_rotate_image(&canonical, 90).unwrap(),
        ),
    ];
    for (orient, mut img) in cases {
        img.set_orientation(orient);
        let oriented = auto_orient_image(&img).unwrap();
        assert_eq!(oriented.orientation(), Orientation::TopLeft);
        assert_images_exact(&oriented, &canonical);
    }
}

#[test]
fn crop_tiles_excerpt_extent_chop_splice_shave_roll_and_trim() {
    let grid = make_coord_grid(10, 8).unwrap();

    // Crop + repage
    let cropped = crop_image(&grid, "4x3+2+1", GravityType::NorthWest).unwrap();
    assert_eq!((cropped.width(), cropped.height()), (4, 3));
    assert_eq!(cropped.page(), Rectangle::new(10, 8, 2, 1));
    let mut repaged = cropped.clone();
    repaged.reset_page();
    assert_eq!(repaged.page(), Rectangle::new(4, 3, 0, 0));

    // Partial overlap clip & out-of-bounds error
    let clipped = crop_image(&grid, "5x5+8+6", GravityType::NorthWest).unwrap();
    assert_eq!((clipped.width(), clipped.height()), (2, 2));
    assert!(crop_image(&grid, "4x4+20+20", GravityType::NorthWest).is_err());

    // Tiles
    let tiles = crop_image_to_tiles(&grid, "50%x50%").unwrap();
    assert_eq!(tiles.len(), 4);
    assert_eq!((tiles[0].width(), tiles[0].height()), (5, 4));

    // Excerpt resets page
    let ex = excerpt_image(&grid, Rectangle::new(3, 2, 1, 1)).unwrap();
    assert_eq!(ex.page(), Rectangle::new(3, 2, 0, 0));

    // Extent with negative offset
    let ext = extent_image(&grid, "12x10-1-1", GravityType::NorthWest).unwrap();
    assert_eq!((ext.width(), ext.height()), (12, 10));
    assert_eq!(ext.pixel(0, 0).unwrap(), &[QUANTUM_RANGE; 3]);
    assert_eq!(ext.pixel(1, 1).unwrap(), grid.pixel(0, 0).unwrap());

    // Chop & Splice
    let chopped = chop_image(&grid, "2x1+3+2", GravityType::NorthWest).unwrap();
    assert_eq!((chopped.width(), chopped.height()), (8, 7));
    let spliced = splice_image(&grid, "2x1+3+2", GravityType::NorthWest).unwrap();
    assert_eq!((spliced.width(), spliced.height()), (12, 9));

    // Shave
    let shaved = shave_image(&grid, "2x1").unwrap();
    assert_eq!((shaved.width(), shaved.height()), (6, 6));
    assert!(shave_image(&grid, "5x1").is_err());

    // Roll inverse invariant
    let rolled = roll_image(&grid, 3, -2).unwrap();
    let unrolled = roll_image(&rolled, -3, 2).unwrap();
    assert_images_exact(&unrolled, &grid);
    let rolled_geom = roll_image_geometry(&grid, "+3-2").unwrap();
    assert_images_exact(&rolled_geom, &rolled);

    // Trim border & solid image error
    let mut framed = make_solid(6, 5, Colorspace::SRgb, false, &[0.0, 0.0, 0.0]).unwrap();
    framed.set_pixel(2, 2, &[QUANTUM_RANGE, 0.0, 0.0]).unwrap();
    framed.set_pixel(3, 3, &[0.0, QUANTUM_RANGE, 0.0]).unwrap();
    let trimmed = trim_image(&framed, 0.0).unwrap();
    assert_eq!((trimmed.width(), trimmed.height()), (2, 2));
    assert_eq!(trimmed.page(), Rectangle::new(6, 5, 2, 2));

    let solid = make_solid(4, 4, Colorspace::SRgb, false, &[100.0, 100.0, 100.0]).unwrap();
    assert!(trim_image(&solid, 5.0).is_err());
}

#[test]
fn lossless_transforms_exact_match_oracle_on_rose() {
    if find_magick_binary().is_none() {
        return;
    }
    let rose_bytes = load_rose_bytes();
    let rose = rimagemagick::coders::pnm::read_pnm(&rose_bytes).unwrap();

    let cases: Vec<(&[&str], rimagemagick::Result<Image>)> = vec![
        (&["-flip"], flip_image(&rose)),
        (&["-flop"], flop_image(&rose)),
        (&["-transpose"], transpose_image(&rose)),
        (&["-transverse"], transverse_image(&rose)),
        (&["-rotate", "90"], integral_rotate_image(&rose, 90)),
        (&["-rotate", "180"], integral_rotate_image(&rose, 180)),
        (&["-rotate", "270"], integral_rotate_image(&rose, 270)),
        (
            &["-crop", "17x9+10+10", "+repage"],
            crop_image(&rose, "17x9+10+10", GravityType::NorthWest),
        ),
        (
            &["-crop", "60x70+10+10", "+repage"],
            crop_image(&rose, "60x70+10+10", GravityType::NorthWest),
        ),
        (
            &["-chop", "80x60+10+20"],
            chop_image(&rose, "80x60+10+20", GravityType::NorthWest),
        ),
        (
            &["-chop", "8x6+20+30"],
            chop_image(&rose, "8x6+20+30", GravityType::NorthWest),
        ),
        (&["-shave", "10x10"], shave_image(&rose, "10x10")),
        (&["-roll", "+20+10"], roll_image_geometry(&rose, "+20+10")),
        (
            &["-extent", "1200x1200-100-100"],
            extent_image(&rose, "1200x1200-100-100", GravityType::NorthWest),
        ),
        (&["-trim", "+repage"], trim_image(&rose, 0.0)),
        (&["-fuzz", "5%", "-trim", "+repage"], trim_image(&rose, 5.0)),
    ];

    for (args, res) in cases {
        let actual = res.unwrap_or_else(|e| panic!("failed for {args:?}: {e}"));
        let expected = run_oracle_magick(args, &rose_bytes).unwrap();
        assert_images_exact(&actual, &expected);
    }
}
