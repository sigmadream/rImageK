use rimagemagick::geometry::{
    AffineMatrix, GeometryFlags, GravityType, RectangleInfo, gravity_adjust_geometry,
    parse_affine_geometry, parse_geometry, parse_gravity_geometry, parse_meta_geometry,
    parse_page_geometry, parse_region_geometry,
};

#[test]
fn parse_geometry_components_and_flags() {
    let (flags, info) = parse_geometry("100x200+10-20").unwrap();
    assert!(flags.contains(GeometryFlags::ALL_VALUES));
    assert!(flags.contains(GeometryFlags::SEPARATOR_VALUE));
    assert!(flags.contains(GeometryFlags::Y_NEGATIVE));
    assert!(!flags.contains(GeometryFlags::X_NEGATIVE));
    assert_eq!(
        (info.rho, info.sigma, info.xi, info.psi),
        (100.0, 200.0, 10.0, -20.0)
    );

    let (flags, info) = parse_geometry("12.5x34.25").unwrap();
    assert!(flags.contains(GeometryFlags::DECIMAL_VALUE));
    assert_eq!((info.rho, info.sigma), (12.5, 34.25));

    let (flags, info) = parse_geometry("+20+10").unwrap();
    assert!(flags.contains(GeometryFlags::X_VALUE));
    assert!(flags.contains(GeometryFlags::Y_VALUE));
    assert!(!flags.contains(GeometryFlags::WIDTH_VALUE));
    assert_eq!((info.xi, info.psi), (20.0, 10.0));

    let (flags, info) = parse_geometry("-15-25").unwrap();
    assert!(flags.contains(GeometryFlags::X_NEGATIVE));
    assert!(flags.contains(GeometryFlags::Y_NEGATIVE));
    assert_eq!((info.xi, info.psi), (-15.0, -25.0));
}

#[test]
fn resize_modifiers_match_1000x500_specification() {
    let cases = [
        ("500x500", (500, 250)),
        ("x250", (500, 250)),
        ("500", (500, 250)),
        ("500x500!", (500, 500)),
        ("500x500^", (1000, 500)),
        ("2000x2000>", (1000, 500)),
        ("500x500<", (1000, 500)),
        ("50%", (500, 250)),
        ("200%x50%", (2000, 250)),
        ("150x75%", (1500, 375)),
    ];
    for (spec, expected) in cases {
        let (_, rect) = parse_meta_geometry(spec, 1000, 500).unwrap();
        assert_eq!((rect.width, rect.height), expected, "spec={spec}");
    }

    let (flags, area_rect) = parse_meta_geometry("100000@", 1000, 500).unwrap();
    assert!(flags.contains(GeometryFlags::AREA_VALUE));
    assert_eq!((area_rect.width, area_rect.height), (447, 224));

    let (flags, approx_rect) = parse_meta_geometry("400x400~", 1000, 500).unwrap();
    assert!(flags.contains(GeometryFlags::APPROXIMATE_VALUE));
    assert_eq!((approx_rect.width, approx_rect.height), (400, 200));
}

#[test]
fn gravity_page_region_and_affine_parsers() {
    let mut rect = RectangleInfo::new(20, 10, 5, 3);
    gravity_adjust_geometry(100, 50, GravityType::Center, &mut rect);
    assert_eq!((rect.x, rect.y), (45, 23));

    let se = parse_gravity_geometry(GravityType::SouthEast, "20x10+5+3", 100, 50).unwrap();
    assert_eq!((se.x, se.y), (75, 37));

    let nw = parse_gravity_geometry(GravityType::NorthWest, "20x10+5+3", 100, 50).unwrap();
    assert_eq!((nw.x, nw.y), (5, 3));

    let (_, page) = parse_page_geometry("1200x1200-100-100", 70, 46).unwrap();
    assert_eq!(
        (page.width, page.height, page.x, page.y),
        (1200, 1200, -100, -100)
    );

    let (_, region) = parse_region_geometry("17x9+10+10", 70, 46).unwrap();
    assert_eq!(
        (region.width, region.height, region.x, region.y),
        (17, 9, 10, 10)
    );

    let affine = parse_affine_geometry("1, 0, 0.785, 1, 10, -5").unwrap();
    assert_eq!(
        affine,
        AffineMatrix {
            sx: 1.0,
            rx: 0.0,
            ry: 0.785,
            sy: 1.0,
            tx: 10.0,
            ty: -5.0,
        }
    );
}

#[test]
fn invalid_geometry_inputs_return_errors() {
    for bad in [
        "",
        "   ",
        "abc",
        "-10x-20",
        "10x-20",
        "0x10",
        "NaN",
        "100xNaN",
        "999999999999999999999999999999x10",
        "100x200?",
        "0@",
    ] {
        assert!(
            parse_meta_geometry(bad, 1000, 500).is_err(),
            "expected err for '{bad}'"
        );
    }
    assert!(parse_affine_geometry("1,2,3").is_err());
    assert!(parse_affine_geometry("1,2,NaN,4,5,6").is_err());
}
