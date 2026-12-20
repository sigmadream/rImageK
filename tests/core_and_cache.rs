use rimagemagick::error::Error;
use rimagemagick::image::{
    AlphaTrait, ChannelMask, Colorspace, Image, Orientation, PixelTrait, Rectangle, Resolution,
    ResolutionUnit,
};
use rimagemagick::quantum::QUANTUM_RANGE;
use rimagemagick::virtual_pixel::VirtualPixelMethod;

#[test]
fn image_metadata_deep_copy() {
    let mut img = Image::new(4, 3, Colorspace::SRgb, true).unwrap();
    assert_eq!(img.width(), 4);
    assert_eq!(img.height(), 3);
    assert_eq!(img.channels(), 4);
    assert!(img.has_alpha());
    assert_eq!(img.alpha_trait(), AlphaTrait::Blend);
    assert_eq!(img.page(), Rectangle::new(4, 3, 0, 0));

    img.set_page(Rectangle::new(10, 10, 2, 3));
    img.set_resolution(Resolution {
        x: 300.0,
        y: 300.0,
        unit: ResolutionUnit::PixelsPerInch,
    });
    img.set_orientation(Orientation::from_exif(6));
    assert_eq!(img.orientation(), Orientation::RightTop);
    img.set_channel_mask(ChannelMask::RED);
    img.set_channel_trait(3, PixelTrait::COPY).unwrap();
    img.set_write_mask(Some(vec![QUANTUM_RANGE; 12])).unwrap();
    img.set_profile("exif", vec![1, 2, 3, 4]);
    img.set_property("comment", "hello");
    img.set_artifact("jpeg:colorspace", "sRGB");
    img.set_pixel(1, 1, &[100.0, 200.0, 300.0, 400.0]).unwrap();

    let mut cloned = img.clone();
    cloned.set_pixel(1, 1, &[999.0, 0.0, 0.0, 0.0]).unwrap();
    assert_eq!(img.pixel(1, 1).unwrap(), &[100.0, 200.0, 300.0, 400.0]);
    assert_eq!(cloned.pixel(1, 1).unwrap(), &[999.0, 0.0, 0.0, 0.0]);

    cloned.strip();
    assert!(cloned.profiles().is_empty());
    assert!(cloned.properties().is_empty());
    assert_eq!(img.profile("exif"), Some(&[1, 2, 3, 4][..]));
}

#[test]
fn cache_errors_and_scanline_views() {
    assert!(matches!(
        Image::new(0, 10, Colorspace::SRgb, false),
        Err(Error::InvalidDimensions {
            width: 0,
            height: 10
        })
    ));
    assert!(matches!(
        Image::new(usize::MAX, 2, Colorspace::SRgb, false),
        Err(Error::AllocationOverflow)
    ));

    let mut img = Image::new(3, 2, Colorspace::SRgb, false).unwrap();
    {
        let mut view_mut = img.cache_view_mut();
        let row0 = view_mut.get_scanline_mut(0).unwrap();
        row0.copy_from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
        view_mut.set_pixel(2, 1, &[10.0, 20.0, 30.0]).unwrap();
    }

    let view = img.cache_view();
    assert_eq!(view.get_scanline(0).unwrap().len(), 9);
    assert_eq!(view.get_authentic_pixel(2, 1).unwrap(), &[10.0, 20.0, 30.0]);
    assert!(matches!(
        view.get_authentic_pixel(3, 0),
        Err(Error::OutOfBounds { .. })
    ));
}

#[test]
fn virtual_pixel_methods_cover_all_policies() {
    let mut img = Image::new(3, 2, Colorspace::SRgb, true).unwrap();
    for y in 0..2 {
        for x in 0..3 {
            let v = (y * 10 + x + 1) as f32;
            img.set_pixel(x, y, &[v, v * 2.0, v * 3.0, QUANTUM_RANGE])
                .unwrap();
        }
    }
    img.set_background_color([11.0, 22.0, 33.0, 44.0]);

    let mut px = [0.0f32; 4];

    img.set_virtual_pixel_method(VirtualPixelMethod::Edge);
    img.cache_view().get_virtual_pixel(-2, -1, &mut px).unwrap();
    assert_eq!(px, [1.0, 2.0, 3.0, QUANTUM_RANGE]);
    img.cache_view().get_virtual_pixel(10, 10, &mut px).unwrap();
    assert_eq!(px, [13.0, 26.0, 39.0, QUANTUM_RANGE]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Background);
    img.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [11.0, 22.0, 33.0, 44.0]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Transparent);
    img.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [0.0, 0.0, 0.0, 0.0]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Black);
    img.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [0.0, 0.0, 0.0, QUANTUM_RANGE]);

    img.set_virtual_pixel_method(VirtualPixelMethod::White);
    img.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [QUANTUM_RANGE; 4]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Tile);
    img.cache_view().get_virtual_pixel(-1, -1, &mut px).unwrap();
    assert_eq!(px, [13.0, 26.0, 39.0, QUANTUM_RANGE]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Mirror);
    img.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [1.0, 2.0, 3.0, QUANTUM_RANGE]);
    img.cache_view().get_virtual_pixel(3, 0, &mut px).unwrap();
    assert_eq!(px, [3.0, 6.0, 9.0, QUANTUM_RANGE]);

    img.set_virtual_pixel_method(VirtualPixelMethod::Dither);
    img.cache_view().get_virtual_pixel(-5, 0, &mut px).unwrap();
    assert!(px[0] >= 1.0 && px[0] <= 13.0);

    let mut scanline = vec![0.0f32; 5 * 4];
    img.set_virtual_pixel_method(VirtualPixelMethod::Edge);
    img.cache_view()
        .get_virtual_scanline(-1, 0, 5, &mut scanline)
        .unwrap();
    assert_eq!(&scanline[0..4], &[1.0, 2.0, 3.0, QUANTUM_RANGE]);
    assert_eq!(&scanline[4..8], &[1.0, 2.0, 3.0, QUANTUM_RANGE]);
    assert_eq!(&scanline[8..12], &[2.0, 4.0, 6.0, QUANTUM_RANGE]);
    assert_eq!(&scanline[12..16], &[3.0, 6.0, 9.0, QUANTUM_RANGE]);
    assert_eq!(&scanline[16..20], &[3.0, 6.0, 9.0, QUANTUM_RANGE]);
}

#[test]
fn cmyk_and_gray_convert_constant_background_and_virtual_pixels() {
    let mut cmyk = Image::new(2, 2, Colorspace::Cmyk, false).unwrap();
    cmyk.fill_background().unwrap();
    assert_eq!(cmyk.pixel(0, 0).unwrap(), &[0.0, 0.0, 0.0, 0.0]);

    let mut px = [0.0f32; 4];
    cmyk.set_virtual_pixel_method(VirtualPixelMethod::White);
    cmyk.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [0.0, 0.0, 0.0, 0.0]);

    cmyk.set_virtual_pixel_method(VirtualPixelMethod::Black);
    cmyk.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [0.0, 0.0, 0.0, QUANTUM_RANGE]);

    cmyk.set_background_color([QUANTUM_RANGE, 0.0, 0.0, QUANTUM_RANGE]);
    cmyk.set_virtual_pixel_method(VirtualPixelMethod::Background);
    cmyk.cache_view().get_virtual_pixel(-1, 0, &mut px).unwrap();
    assert_eq!(px, [0.0, QUANTUM_RANGE, QUANTUM_RANGE, 0.0]);

    let mut gray = Image::new(2, 2, Colorspace::Gray, false).unwrap();
    gray.set_background_color([0.0, QUANTUM_RANGE, 0.0, QUANTUM_RANGE]);
    gray.fill_background().unwrap();
    assert!((gray.pixel(0, 0).unwrap()[0] - (0.715158 * QUANTUM_RANGE as f64) as f32).abs() < 1.0);
}
