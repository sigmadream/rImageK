//! Netpbm 계열 포맷(P1~P6: PBM, PGM, PPM)의 ASCII 및 바이너리 인코딩·디코딩을 제공합니다.

use crate::error::{Error, Result};
use crate::image::{Colorspace, Image};
use crate::quantum::{QUANTUM_RANGE, Quantum, scale_maxval_to_quantum, scale_quantum_to_maxval};

/// 지원하는 PNM 매직 헤더 종류입니다(P1~P3: ASCII, P4~P6: 바이너리).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PnmVariant {
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
}

struct PnmScanner<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> PnmScanner<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    fn skip_ws_and_comments(&mut self) {
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'#' {
                self.pos += 1;
                while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
                    self.pos += 1;
                }
            } else if b.is_ascii_whitespace() {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn next_token(&mut self) -> Result<&'a str> {
        self.skip_ws_and_comments();
        let start = self.pos;
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b.is_ascii_whitespace() || b == b'#' {
                break;
            }
            self.pos += 1;
        }
        if start == self.pos {
            return Err(Error::CorruptImage("unexpected EOF in PNM header".into()));
        }
        std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| Error::CorruptImage("non-UTF8 token in PNM header".into()))
    }

    fn next_usize(&mut self) -> Result<usize> {
        let tok = self.next_token()?;
        tok.parse::<usize>()
            .map_err(|_| Error::CorruptImage(format!("invalid PNM integer token: {tok}")))
    }

    fn consume_single_whitespace(&mut self) -> Result<()> {
        if self.pos >= self.bytes.len() {
            return Err(Error::CorruptImage(
                "truncated PNM header before payload".into(),
            ));
        }
        let b = self.bytes[self.pos];
        if !b.is_ascii_whitespace() {
            return Err(Error::CorruptImage(
                "expected whitespace delimiter before PNM binary payload".into(),
            ));
        }
        self.pos += 1;
        Ok(())
    }

    fn remaining(&self) -> &'a [u8] {
        &self.bytes[self.pos..]
    }
}

/// PNM(P1~P6) 바이트 데이터를 파싱해 `Image`로 디코딩합니다.
pub fn read_pnm(bytes: &[u8]) -> Result<Image> {
    let mut scanner = PnmScanner::new(bytes);
    let magic = scanner.next_token()?;
    let variant = match magic {
        "P1" => PnmVariant::P1,
        "P2" => PnmVariant::P2,
        "P3" => PnmVariant::P3,
        "P4" => PnmVariant::P4,
        "P5" => PnmVariant::P5,
        "P6" => PnmVariant::P6,
        other => {
            return Err(Error::UnsupportedFormat(format!(
                "unsupported PNM magic: {other}"
            )));
        }
    };

    let width = scanner.next_usize()?;
    let height = scanner.next_usize()?;
    if width == 0 || height == 0 {
        return Err(Error::InvalidDimensions { width, height });
    }

    let maxval: u16 = match variant {
        PnmVariant::P1 | PnmVariant::P4 => 1,
        _ => {
            let mv = scanner.next_usize()?;
            if mv == 0 || mv > 65535 {
                return Err(Error::CorruptImage(format!("invalid PNM maxval: {mv}")));
            }
            mv as u16
        }
    };

    let (colorspace, channels) = match variant {
        PnmVariant::P1 | PnmVariant::P2 | PnmVariant::P4 | PnmVariant::P5 => (Colorspace::Gray, 1),
        PnmVariant::P3 | PnmVariant::P6 => (Colorspace::SRgb, 3),
    };

    let sample_count = width
        .checked_mul(height)
        .and_then(|n| n.checked_mul(channels))
        .ok_or(Error::AllocationOverflow)?;
    let mut pixels: Vec<Quantum> = Vec::with_capacity(sample_count);

    match variant {
        PnmVariant::P1 => {
            for _ in 0..sample_count {
                scanner.skip_ws_and_comments();
                if scanner.pos >= bytes.len() {
                    return Err(Error::CorruptImage("truncated P1 data".into()));
                }
                let bit = bytes[scanner.pos];
                scanner.pos += 1;
                match bit {
                    b'0' => pixels.push(QUANTUM_RANGE),
                    b'1' => pixels.push(0.0),
                    _ => {
                        return Err(Error::CorruptImage(format!("invalid P1 bit value: {bit}")));
                    }
                }
            }
        }
        PnmVariant::P2 | PnmVariant::P3 => {
            for _ in 0..sample_count {
                let v = scanner.next_usize()?;
                if v > maxval as usize {
                    return Err(Error::CorruptImage(format!(
                        "PNM sample {v} exceeds maxval {maxval}"
                    )));
                }
                pixels.push(scale_maxval_to_quantum(v as u16, maxval));
            }
        }
        PnmVariant::P4 => {
            scanner.consume_single_whitespace()?;
            let row_bytes = width.div_ceil(8);
            let needed = row_bytes
                .checked_mul(height)
                .ok_or(Error::AllocationOverflow)?;
            let data = scanner.remaining();
            if data.len() < needed {
                return Err(Error::CorruptImage("truncated P4 binary data".into()));
            }
            for y in 0..height {
                let row = &data[y * row_bytes..(y + 1) * row_bytes];
                for x in 0..width {
                    let byte = row[x / 8];
                    let bit = (byte >> (7 - (x % 8))) & 1;
                    pixels.push(if bit == 0 { QUANTUM_RANGE } else { 0.0 });
                }
            }
        }
        PnmVariant::P5 | PnmVariant::P6 => {
            scanner.consume_single_whitespace()?;
            let bytes_per_sample = if maxval <= 255 { 1 } else { 2 };
            let needed = sample_count
                .checked_mul(bytes_per_sample)
                .ok_or(Error::AllocationOverflow)?;
            let data = scanner.remaining();
            if data.len() < needed {
                return Err(Error::CorruptImage(format!(
                    "truncated PNM binary payload: got {} bytes, expected {needed}",
                    data.len()
                )));
            }
            if bytes_per_sample == 1 {
                for &b in &data[..needed] {
                    pixels.push(scale_maxval_to_quantum(b as u16, maxval));
                }
            } else {
                for &chunk in data[..needed].as_chunks::<2>().0 {
                    let v = u16::from_be_bytes(chunk);
                    pixels.push(scale_maxval_to_quantum(v, maxval));
                }
            }
        }
    }

    Image::from_pixels(width, height, colorspace, false, pixels)
}

pub fn write_pnm(image: &Image, maxval: u16) -> Result<Vec<u8>> {
    if maxval == 0 {
        return Err(Error::InvalidArgument("PNM maxval must be >= 1".into()));
    }
    let (magic, channels) = match (image.colorspace(), image.channels()) {
        (Colorspace::Gray, 1) => ("P5", 1),
        (Colorspace::SRgb | Colorspace::Rgb, 3) => ("P6", 3),
        (cs, ch) => {
            return Err(Error::UnsupportedFormat(format!(
                "PNM writer does not support {cs:?} with {ch} channels"
            )));
        }
    };

    let header = format!("{magic}\n{} {}\n{maxval}\n", image.width(), image.height());
    let bytes_per_sample = if maxval <= 255 { 1 } else { 2 };
    let sample_count = image.width() * image.height() * channels;
    let mut out = Vec::with_capacity(header.len() + sample_count * bytes_per_sample);
    out.extend_from_slice(header.as_bytes());

    if bytes_per_sample == 1 {
        for &q in image.pixels() {
            out.push(scale_quantum_to_maxval(q, maxval) as u8);
        }
    } else {
        for &q in image.pixels() {
            let v = scale_quantum_to_maxval(q, maxval);
            out.extend_from_slice(&v.to_be_bytes());
        }
    }

    Ok(out)
}
