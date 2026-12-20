//! 인터리브(interleaved) 방식으로 픽셀을 저장하는 `PixelCache`와
//! 읽기 전용 가상 픽셀 뷰(`CacheView`), 가변 뷰(`CacheViewMut`)를 제공합니다.

use crate::error::{Error, Result};
use crate::image::{Colorspace, write_rgba_as_colorspace};
use crate::quantum::Quantum;
use crate::virtual_pixel::{VirtualPixelLookup, VirtualPixelMethod, resolve_virtual_pixel};

/// 행 우선(row-major), 채널 인터리브 순서로 `Quantum` 샘플을 보관하는 픽셀 버퍼입니다.
#[derive(Debug, Clone, PartialEq)]
pub struct PixelCache {
    width: usize,
    height: usize,
    channels: usize,
    data: Vec<Quantum>,
}

impl PixelCache {
    pub fn new(width: usize, height: usize, channels: usize) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions { width, height });
        }
        if channels == 0 {
            return Err(Error::InvalidChannelCount(channels));
        }
        let len = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(channels))
            .ok_or(Error::AllocationOverflow)?;
        Ok(Self {
            width,
            height,
            channels,
            data: vec![0.0; len],
        })
    }

    pub fn from_vec(
        width: usize,
        height: usize,
        channels: usize,
        data: Vec<Quantum>,
    ) -> Result<Self> {
        if width == 0 || height == 0 {
            return Err(Error::InvalidDimensions { width, height });
        }
        if channels == 0 {
            return Err(Error::InvalidChannelCount(channels));
        }
        let expected = width
            .checked_mul(height)
            .and_then(|n| n.checked_mul(channels))
            .ok_or(Error::AllocationOverflow)?;
        if data.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "pixel buffer length mismatch: got {}, expected {expected}",
                data.len()
            )));
        }
        Ok(Self {
            width,
            height,
            channels,
            data,
        })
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
    pub fn channels(&self) -> usize {
        self.channels
    }

    #[inline]
    pub fn row_stride(&self) -> usize {
        self.width * self.channels
    }

    #[inline]
    pub fn as_slice(&self) -> &[Quantum] {
        &self.data
    }

    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Quantum] {
        &mut self.data
    }

    pub fn row(&self, y: usize) -> Result<&[Quantum]> {
        if y >= self.height {
            return Err(Error::OutOfBounds {
                x: 0,
                y: y as isize,
                width: self.width,
                height: self.height,
            });
        }
        let stride = self.row_stride();
        let start = y * stride;
        Ok(&self.data[start..start + stride])
    }

    pub fn row_mut(&mut self, y: usize) -> Result<&mut [Quantum]> {
        if y >= self.height {
            return Err(Error::OutOfBounds {
                x: 0,
                y: y as isize,
                width: self.width,
                height: self.height,
            });
        }
        let stride = self.row_stride();
        let start = y * stride;
        Ok(&mut self.data[start..start + stride])
    }

    pub fn pixel(&self, x: usize, y: usize) -> Result<&[Quantum]> {
        if x >= self.width || y >= self.height {
            return Err(Error::OutOfBounds {
                x: x as isize,
                y: y as isize,
                width: self.width,
                height: self.height,
            });
        }
        let idx = (y * self.width + x) * self.channels;
        Ok(&self.data[idx..idx + self.channels])
    }

    pub fn pixel_mut(&mut self, x: usize, y: usize) -> Result<&mut [Quantum]> {
        if x >= self.width || y >= self.height {
            return Err(Error::OutOfBounds {
                x: x as isize,
                y: y as isize,
                width: self.width,
                height: self.height,
            });
        }
        let idx = (y * self.width + x) * self.channels;
        Ok(&mut self.data[idx..idx + self.channels])
    }

    pub fn set_pixel(&mut self, x: usize, y: usize, values: &[Quantum]) -> Result<()> {
        if values.len() != self.channels {
            return Err(Error::InvalidArgument(format!(
                "pixel channel length mismatch: got {}, expected {}",
                values.len(),
                self.channels
            )));
        }
        let dst = self.pixel_mut(x, y)?;
        dst.copy_from_slice(values);
        Ok(())
    }

    pub fn fill(&mut self, pixel: &[Quantum]) -> Result<()> {
        if pixel.len() != self.channels {
            return Err(Error::InvalidArgument(format!(
                "fill pixel channel length mismatch: got {}, expected {}",
                pixel.len(),
                self.channels
            )));
        }
        for chunk in self.data.chunks_exact_mut(self.channels) {
            chunk.copy_from_slice(pixel);
        }
        Ok(())
    }
}

/// 경계 밖 좌표에 `VirtualPixelMethod`를 적용해 안전하게 픽셀을 읽는 읽기 전용 뷰입니다.
#[derive(Debug, Clone, Copy)]
pub struct CacheView<'a> {
    cache: &'a PixelCache,
    virtual_method: VirtualPixelMethod,
    background: [Quantum; 4],
    colorspace: Colorspace,
    has_alpha: bool,
}

impl<'a> CacheView<'a> {
    pub fn new(
        cache: &'a PixelCache,
        virtual_method: VirtualPixelMethod,
        background: [Quantum; 4],
        colorspace: Colorspace,
        has_alpha: bool,
    ) -> Self {
        Self {
            cache,
            virtual_method,
            background,
            colorspace,
            has_alpha,
        }
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.cache.width()
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.cache.height()
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.cache.channels()
    }

    #[inline]
    pub fn virtual_pixel_method(&self) -> VirtualPixelMethod {
        self.virtual_method
    }

    pub fn get_scanline(&self, y: usize) -> Result<&'a [Quantum]> {
        self.cache.row(y)
    }

    pub fn get_authentic_pixel(&self, x: usize, y: usize) -> Result<&'a [Quantum]> {
        self.cache.pixel(x, y)
    }

    pub fn get_virtual_pixel(&self, x: isize, y: isize, out: &mut [Quantum]) -> Result<()> {
        let ch = self.cache.channels();
        if out.len() != ch {
            return Err(Error::InvalidArgument(format!(
                "output buffer length mismatch: got {}, expected {ch}",
                out.len()
            )));
        }

        match resolve_virtual_pixel(
            self.virtual_method,
            x,
            y,
            self.cache.width(),
            self.cache.height(),
            self.background,
        ) {
            VirtualPixelLookup::InBounds { x: ix, y: iy } => {
                let src = self.cache.pixel(ix, iy)?;
                out.copy_from_slice(src);
            }
            VirtualPixelLookup::Constant(rgba) => {
                write_rgba_as_colorspace(rgba, self.colorspace, self.has_alpha, out);
            }
        }
        Ok(())
    }

    pub fn get_virtual_scanline(
        &self,
        x_start: isize,
        y: isize,
        width: usize,
        out: &mut [Quantum],
    ) -> Result<()> {
        let ch = self.cache.channels();
        let expected = width.checked_mul(ch).ok_or(Error::AllocationOverflow)?;
        if out.len() != expected {
            return Err(Error::InvalidArgument(format!(
                "virtual scanline buffer length mismatch: got {}, expected {expected}",
                out.len()
            )));
        }

        if x_start >= 0
            && y >= 0
            && (y as usize) < self.cache.height()
            && (x_start as usize)
                .checked_add(width)
                .is_some_and(|end| end <= self.cache.width())
        {
            let row = self.cache.row(y as usize)?;
            let start = (x_start as usize) * ch;
            out.copy_from_slice(&row[start..start + expected]);
            return Ok(());
        }

        for i in 0..width {
            let offset = i * ch;
            self.get_virtual_pixel(x_start + i as isize, y, &mut out[offset..offset + ch])?;
        }
        Ok(())
    }
}

/// `PixelCache`의 스캔라인과 개별 픽셀을 수정하기 위한 가변 뷰입니다.
#[derive(Debug)]
pub struct CacheViewMut<'a> {
    cache: &'a mut PixelCache,
}

impl<'a> CacheViewMut<'a> {
    pub fn new(cache: &'a mut PixelCache) -> Self {
        Self { cache }
    }

    #[inline]
    pub fn width(&self) -> usize {
        self.cache.width()
    }

    #[inline]
    pub fn height(&self) -> usize {
        self.cache.height()
    }

    #[inline]
    pub fn channels(&self) -> usize {
        self.cache.channels()
    }

    pub fn get_scanline_mut(&mut self, y: usize) -> Result<&mut [Quantum]> {
        self.cache.row_mut(y)
    }

    pub fn set_pixel(&mut self, x: usize, y: usize, values: &[Quantum]) -> Result<()> {
        self.cache.set_pixel(x, y, values)
    }
}
