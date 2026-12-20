//! 핵심 `Image` 구조체와 색공간, 채널 마스크, 방향(EXIF orientation), 해상도, 페이지 메타데이터를 정의합니다.

use std::collections::BTreeMap;

use crate::cache::{CacheView, CacheViewMut, PixelCache};
use crate::error::{Error, Result};
use crate::quantum::{QUANTUM_RANGE, Quantum};
use crate::virtual_pixel::VirtualPixelMethod;

/// ITU-R BT.709 RGB -> Grayscale 변환 휘도 계수입니다.
const REC709_LUMA_R: f64 = 0.212656;
const REC709_LUMA_G: f64 = 0.715158;
const REC709_LUMA_B: f64 = 0.072186;

/// 이미지 픽셀이 표현하는 색공간입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Colorspace {
    Undefined,
    #[default]
    SRgb,
    Rgb,
    Gray,
    Cmyk,
    YCbCr,
}

impl Colorspace {
    #[inline]
    pub fn base_channels(self) -> usize {
        match self {
            Self::Gray => 1,
            Self::Cmyk => 4,
            Self::SRgb | Self::Rgb | Self::YCbCr | Self::Undefined => 3,
        }
    }
}

/// 알파 채널의 합성 방식(활성 여부)을 나타냅니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlphaTrait {
    #[default]
    Undefined,
    Blend,
    Copy,
}

/// 채널별 갱신·복사·블렌딩 속성을 비트 플래그로 표현합니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PixelTrait(u8);

impl PixelTrait {
    pub const UNDEFINED: Self = Self(0);
    pub const COPY: Self = Self(1 << 0);
    pub const UPDATE: Self = Self(1 << 1);
    pub const BLEND: Self = Self(1 << 2);

    #[inline]
    pub const fn bits(self) -> u8 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }
}

/// 연산 대상 채널을 선택하기 위한 비트 마스크입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelMask(u32);

impl ChannelMask {
    pub const UNDEFINED: Self = Self(0);
    pub const RED: Self = Self(1 << 0);
    pub const GRAY: Self = Self(1 << 0);
    pub const CYAN: Self = Self(1 << 0);
    pub const GREEN: Self = Self(1 << 1);
    pub const MAGENTA: Self = Self(1 << 1);
    pub const BLUE: Self = Self(1 << 2);
    pub const YELLOW: Self = Self(1 << 2);
    pub const BLACK: Self = Self(1 << 3);
    pub const ALPHA: Self = Self(1 << 4);
    pub const RGB: Self = Self(Self::RED.0 | Self::GREEN.0 | Self::BLUE.0);
    pub const RGBA: Self = Self(Self::RGB.0 | Self::ALPHA.0);
    pub const CMYK: Self = Self(Self::CYAN.0 | Self::MAGENTA.0 | Self::YELLOW.0 | Self::BLACK.0);
    pub const ALL: Self = Self(0xFFFF_FFFF);

    #[inline]
    pub const fn bits(self) -> u32 {
        self.0
    }

    #[inline]
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self(self.0 | other.0)
    }

    #[inline]
    pub fn contains_channel_index(
        self,
        index: usize,
        colorspace: Colorspace,
        has_alpha: bool,
    ) -> bool {
        let bit = match (colorspace, has_alpha, index) {
            (Colorspace::Gray, _, 0) => Self::GRAY,
            (Colorspace::Gray, true, 1) => Self::ALPHA,
            (Colorspace::Cmyk, _, 0) => Self::CYAN,
            (Colorspace::Cmyk, _, 1) => Self::MAGENTA,
            (Colorspace::Cmyk, _, 2) => Self::YELLOW,
            (Colorspace::Cmyk, _, 3) => Self::BLACK,
            (Colorspace::Cmyk, true, 4) => Self::ALPHA,
            (_, _, 0) => Self::RED,
            (_, _, 1) => Self::GREEN,
            (_, _, 2) => Self::BLUE,
            (_, true, 3) => Self::ALPHA,
            _ => Self(1u32.checked_shl(index as u32).unwrap_or(0)),
        };
        self.contains(bit)
    }
}

impl Default for ChannelMask {
    fn default() -> Self {
        Self::ALL
    }
}

/// EXIF Orientation 태그(1~8)에 대응하는 이미지 회전·반전 방향입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[repr(u8)]
pub enum Orientation {
    #[default]
    Undefined = 0,
    TopLeft = 1,
    TopRight = 2,
    BottomRight = 3,
    BottomLeft = 4,
    LeftTop = 5,
    RightTop = 6,
    RightBottom = 7,
    LeftBottom = 8,
}

impl Orientation {
    pub fn from_exif(value: u16) -> Self {
        match value {
            1 => Self::TopLeft,
            2 => Self::TopRight,
            3 => Self::BottomRight,
            4 => Self::BottomLeft,
            5 => Self::LeftTop,
            6 => Self::RightTop,
            7 => Self::RightBottom,
            8 => Self::LeftBottom,
            _ => Self::Undefined,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ResolutionUnit {
    #[default]
    Undefined,
    PixelsPerInch,
    PixelsPerCentimeter,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Resolution {
    pub x: f64,
    pub y: f64,
    pub unit: ResolutionUnit,
}

impl Default for Resolution {
    fn default() -> Self {
        Self {
            x: 72.0,
            y: 72.0,
            unit: ResolutionUnit::PixelsPerInch,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Rectangle {
    pub width: usize,
    pub height: usize,
    pub x: isize,
    pub y: isize,
}

impl Rectangle {
    pub const fn new(width: usize, height: usize, x: isize, y: isize) -> Self {
        Self {
            width,
            height,
            x,
            y,
        }
    }
}

/// 픽셀 데이터와 메타데이터(색공간, 페이지, 해상도, EXIF/ICC 프로파일 등)를 함께 보유하는 핵심 이미지 모델입니다.
#[derive(Debug, Clone, PartialEq)]
pub struct Image {
    width: usize,
    height: usize,
    colorspace: Colorspace,
    alpha_trait: AlphaTrait,
    channel_traits: Vec<PixelTrait>,
    channel_mask: ChannelMask,
    write_mask: Option<Vec<Quantum>>,
    page: Rectangle,
    resolution: Resolution,
    orientation: Orientation,
    virtual_pixel_method: VirtualPixelMethod,
    background_color: [Quantum; 4],
    profiles: BTreeMap<String, Vec<u8>>,
    properties: BTreeMap<String, String>,
    artifacts: BTreeMap<String, String>,
    quality: Option<u8>,
    cache: PixelCache,
}

pub type ImageList = Vec<Image>;

fn default_image(
    width: usize,
    height: usize,
    colorspace: Colorspace,
    alpha_trait: AlphaTrait,
    channels: usize,
    cache: PixelCache,
) -> Image {
    let mut channel_traits = vec![PixelTrait::UPDATE; channels];
    if alpha_trait != AlphaTrait::Undefined {
        channel_traits[channels - 1] = PixelTrait::UPDATE.union(PixelTrait::BLEND);
    }
    Image {
        width,
        height,
        colorspace,
        alpha_trait,
        channel_traits,
        channel_mask: ChannelMask::ALL,
        write_mask: None,
        page: Rectangle::new(width, height, 0, 0),
        resolution: Resolution::default(),
        orientation: Orientation::Undefined,
        virtual_pixel_method: VirtualPixelMethod::Edge,
        background_color: [QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE, QUANTUM_RANGE],
        profiles: BTreeMap::new(),
        properties: BTreeMap::new(),
        artifacts: BTreeMap::new(),
        quality: None,
        cache,
    }
}

impl Image {
    pub fn new(
        width: usize,
        height: usize,
        colorspace: Colorspace,
        has_alpha: bool,
    ) -> Result<Self> {
        let base = colorspace.base_channels();
        let channels = base + usize::from(has_alpha);
        let cache = PixelCache::new(width, height, channels)?;
        let alpha_trait = if has_alpha {
            AlphaTrait::Blend
        } else {
            AlphaTrait::Undefined
        };
        Ok(default_image(
            width,
            height,
            colorspace,
            alpha_trait,
            channels,
            cache,
        ))
    }

    pub fn from_pixels(
        width: usize,
        height: usize,
        colorspace: Colorspace,
        has_alpha: bool,
        data: Vec<Quantum>,
    ) -> Result<Self> {
        let base = colorspace.base_channels();
        let channels = base + usize::from(has_alpha);
        let cache = PixelCache::from_vec(width, height, channels, data)?;
        let alpha_trait = if has_alpha {
            AlphaTrait::Blend
        } else {
            AlphaTrait::Undefined
        };
        Ok(default_image(
            width,
            height,
            colorspace,
            alpha_trait,
            channels,
            cache,
        ))
    }

    #[inline]
    pub fn quality(&self) -> Option<u8> {
        self.quality
    }

    pub fn set_quality(&mut self, quality: Option<u8>) {
        self.quality = quality;
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.height
    }

    #[inline]
    pub fn colorspace(&self) -> Colorspace {
        self.colorspace
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.cache.channels()
    }

    #[inline]
    pub fn has_alpha(&self) -> bool {
        self.alpha_trait != AlphaTrait::Undefined
            && self.channels() > self.colorspace.base_channels()
    }

    #[inline]
    pub fn alpha_channel_index(&self) -> Option<usize> {
        if self.has_alpha() {
            Some(self.channels() - 1)
        } else {
            None
        }
    }

    #[inline]
    pub fn alpha_trait(&self) -> AlphaTrait {
        self.alpha_trait
    }

    pub fn set_alpha_trait(&mut self, alpha_trait: AlphaTrait) {
        self.alpha_trait = alpha_trait;
    }

    pub fn channel_traits(&self) -> &[PixelTrait] {
        &self.channel_traits
    }

    pub fn set_channel_trait(&mut self, channel: usize, trait_flags: PixelTrait) -> Result<()> {
        if channel >= self.channel_traits.len() {
            return Err(Error::InvalidArgument(format!(
                "channel index {channel} out of range for {} channels",
                self.channel_traits.len()
            )));
        }
        self.channel_traits[channel] = trait_flags;
        Ok(())
    }

    #[inline]
    pub fn channel_mask(&self) -> ChannelMask {
        self.channel_mask
    }

    pub fn set_channel_mask(&mut self, mask: ChannelMask) {
        self.channel_mask = mask;
    }

    #[inline]
    pub fn write_mask(&self) -> Option<&[Quantum]> {
        self.write_mask.as_deref()
    }

    pub fn set_write_mask(&mut self, mask: Option<Vec<Quantum>>) -> Result<()> {
        if let Some(ref buf) = mask {
            let expected = self
                .width
                .checked_mul(self.height)
                .ok_or(Error::AllocationOverflow)?;
            if buf.len() != expected {
                return Err(Error::InvalidArgument(format!(
                    "write mask length mismatch: got {}, expected {expected}",
                    buf.len()
                )));
            }
        }
        self.write_mask = mask;
        Ok(())
    }

    #[inline]
    pub fn page(&self) -> Rectangle {
        self.page
    }

    pub fn set_page(&mut self, page: Rectangle) {
        self.page = page;
    }

    pub fn reset_page(&mut self) {
        self.page = Rectangle::new(self.width, self.height, 0, 0);
    }

    #[inline]
    pub fn resolution(&self) -> Resolution {
        self.resolution
    }

    pub fn set_resolution(&mut self, resolution: Resolution) {
        self.resolution = resolution;
    }

    #[inline]
    pub fn orientation(&self) -> Orientation {
        self.orientation
    }

    pub fn set_orientation(&mut self, orientation: Orientation) {
        self.orientation = orientation;
    }

    #[inline]
    pub fn virtual_pixel_method(&self) -> VirtualPixelMethod {
        self.virtual_pixel_method
    }

    pub fn set_virtual_pixel_method(&mut self, method: VirtualPixelMethod) {
        self.virtual_pixel_method = method;
    }

    #[inline]
    pub fn background_color(&self) -> [Quantum; 4] {
        self.background_color
    }

    pub fn set_background_color(&mut self, color: [Quantum; 4]) {
        self.background_color = color;
    }

    pub fn background_pixel(&self) -> Vec<Quantum> {
        let mut pixel = vec![0.0; self.channels()];
        write_rgba_as_colorspace(
            self.background_color,
            self.colorspace,
            self.has_alpha(),
            &mut pixel,
        );
        pixel
    }

    pub fn fill_background(&mut self) -> Result<()> {
        let pixel = self.background_pixel();
        self.cache.fill(&pixel)
    }

    pub fn profiles(&self) -> &BTreeMap<String, Vec<u8>> {
        &self.profiles
    }

    pub fn profile(&self, name: &str) -> Option<&[u8]> {
        self.profiles.get(name).map(Vec::as_slice)
    }

    pub fn set_profile(&mut self, name: impl Into<String>, data: Vec<u8>) {
        self.profiles.insert(name.into(), data);
    }

    pub fn remove_profile(&mut self, name: &str) -> Option<Vec<u8>> {
        self.profiles.remove(name)
    }

    pub fn properties(&self) -> &BTreeMap<String, String> {
        &self.properties
    }

    pub fn property(&self, key: &str) -> Option<&str> {
        self.properties.get(key).map(String::as_str)
    }

    pub fn set_property(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.properties.insert(key.into(), value.into());
    }

    pub fn artifacts(&self) -> &BTreeMap<String, String> {
        &self.artifacts
    }

    pub fn artifact(&self, key: &str) -> Option<&str> {
        self.artifacts.get(key).map(String::as_str)
    }

    pub fn set_artifact(&mut self, key: impl Into<String>, value: impl Into<String>) {
        self.artifacts.insert(key.into(), value.into());
    }

    pub fn strip(&mut self) {
        self.profiles.clear();
        self.properties.clear();
    }

    #[inline]
    pub fn cache(&self) -> &PixelCache {
        &self.cache
    }

    #[inline]
    pub fn cache_mut(&mut self) -> &mut PixelCache {
        &mut self.cache
    }

    #[inline]
    pub fn pixels(&self) -> &[Quantum] {
        self.cache.as_slice()
    }

    #[inline]
    pub fn pixels_mut(&mut self) -> &mut [Quantum] {
        self.cache.as_mut_slice()
    }

    pub fn pixel(&self, x: usize, y: usize) -> Result<&[Quantum]> {
        self.cache.pixel(x, y)
    }

    pub fn pixel_mut(&mut self, x: usize, y: usize) -> Result<&mut [Quantum]> {
        self.cache.pixel_mut(x, y)
    }

    pub fn set_pixel(&mut self, x: usize, y: usize, values: &[Quantum]) -> Result<()> {
        self.cache.set_pixel(x, y, values)
    }

    pub fn cache_view(&self) -> CacheView<'_> {
        CacheView::new(
            &self.cache,
            self.virtual_pixel_method,
            self.background_color,
            self.colorspace,
            self.has_alpha(),
        )
    }

    pub fn cache_view_mut(&mut self) -> CacheViewMut<'_> {
        CacheViewMut::new(&mut self.cache)
    }

    pub(crate) fn with_new_pixels(
        &self,
        width: usize,
        height: usize,
        data: Vec<Quantum>,
    ) -> Result<Self> {
        let cache = PixelCache::from_vec(width, height, self.channels(), data)?;
        let mut out = self.clone();
        out.width = width;
        out.height = height;
        out.write_mask = None;
        out.page = Rectangle::new(width, height, 0, 0);
        out.cache = cache;
        Ok(out)
    }
}

pub(crate) fn write_rgba_as_colorspace(
    rgba: [Quantum; 4],
    colorspace: Colorspace,
    has_alpha: bool,
    out: &mut [Quantum],
) {
    let [r, g, b, a] = rgba;
    let base = colorspace.base_channels();
    match colorspace {
        Colorspace::Gray => {
            if !out.is_empty() {
                out[0] = if r == g && g == b {
                    r
                } else {
                    (REC709_LUMA_R * f64::from(r)
                        + REC709_LUMA_G * f64::from(g)
                        + REC709_LUMA_B * f64::from(b)) as Quantum
                };
            }
        }
        Colorspace::Cmyk => {
            let max = f64::from(QUANTUM_RANGE);
            let c = 1.0 - f64::from(r) / max;
            let m = 1.0 - f64::from(g) / max;
            let y = 1.0 - f64::from(b) / max;
            let k = c.min(m).min(y);
            let (cc, mm, yy, kk) = if (1.0 - k).abs() <= f64::EPSILON {
                (0.0, 0.0, 0.0, QUANTUM_RANGE)
            } else {
                let denom = 1.0 - k;
                (
                    ((c - k) / denom * max) as Quantum,
                    ((m - k) / denom * max) as Quantum,
                    ((y - k) / denom * max) as Quantum,
                    (k * max) as Quantum,
                )
            };
            let vals = [cc, mm, yy, kk];
            for (slot, &val) in out.iter_mut().zip(vals.iter()) {
                *slot = val;
            }
        }
        Colorspace::YCbCr => {
            let max = f64::from(QUANTUM_RANGE);
            let (yy, cb, cr) = crate::colorspace::rgb_to_ycbcr(
                f64::from(r) / max,
                f64::from(g) / max,
                f64::from(b) / max,
            );
            let vals = [
                (yy * max) as Quantum,
                (cb * max) as Quantum,
                (cr * max) as Quantum,
            ];
            for (slot, &val) in out.iter_mut().zip(vals.iter()) {
                *slot = val;
            }
        }
        Colorspace::SRgb | Colorspace::Rgb | Colorspace::Undefined => {
            let vals = [r, g, b];
            for (slot, &val) in out.iter_mut().zip(vals.iter()) {
                *slot = val;
            }
        }
    }
    if has_alpha && out.len() > base {
        out[base] = a;
    }
    for slot in out.iter_mut().skip(base + usize::from(has_alpha)) {
        *slot = 0.0;
    }
}
