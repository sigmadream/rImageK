//! JPEG 비트스트림 마커(SOF, DQT, APP0/JFIF, APP1/EXIF·XMP, APP2/ICC, APP14/Adobe) 파싱과
//! 품질 추정 및 메타데이터 세그먼트 직렬화를 제공합니다.

use std::collections::BTreeMap;

use crate::error::{Error, Result};

/// JPEG 8x8 블록의 지그재그(zigzag) 스캔 순서를 자연(row-major) 인덱스로 매핑하는 테이블입니다.
pub const ZIGZAG: [usize; 64] = [
    0, 1, 8, 16, 9, 2, 3, 10, 17, 24, 32, 25, 18, 11, 4, 5, 12, 19, 26, 33, 40, 48, 41, 34, 27, 20,
    13, 6, 7, 14, 21, 28, 35, 42, 49, 56, 57, 50, 43, 36, 29, 22, 15, 23, 30, 37, 44, 51, 58, 59,
    52, 45, 38, 31, 39, 46, 53, 60, 61, 54, 47, 55, 62, 63,
];

pub const MARKER_EOI: u8 = 0xD9;
pub const MARKER_SOS: u8 = 0xDA;
pub const MARKER_DQT: u8 = 0xDB;
pub const MARKER_DRI: u8 = 0xDD;
pub const MARKER_DAC: u8 = 0xCC;
pub const MARKER_COM: u8 = 0xFE;

const EXIF_HEADER: &[u8] = b"Exif\0\0";
const XMP_HEADER: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";
const ICC_HEADER: &[u8] = b"ICC_PROFILE\0";
const MAX_SEGMENT_PAYLOAD: usize = 65533;

/// JPEG 스트림 내부에서 사용하는 색공간 분류입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JpegColorspace {
    Grayscale,
    Rgb,
    YCbCr,
    Cmyk,
    Ycck,
}

impl JpegColorspace {
    pub const fn jcs_value(self) -> u8 {
        match self {
            Self::Grayscale => 1,
            Self::Rgb => 2,
            Self::YCbCr => 3,
            Self::Cmyk => 4,
            Self::Ycck => 5,
        }
    }

    pub fn from_jcs_value(value: u8) -> Option<Self> {
        match value {
            1 => Some(Self::Grayscale),
            2 => Some(Self::Rgb),
            3 => Some(Self::YCbCr),
            4 => Some(Self::Cmyk),
            5 => Some(Self::Ycck),
            _ => None,
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        let text = text.trim();
        if let Ok(value) = text.parse::<u8>() {
            return Self::from_jcs_value(value);
        }
        match text.to_ascii_uppercase().as_str() {
            "GRAYSCALE" | "GRAY" | "LUMA" => Some(Self::Grayscale),
            "RGB" => Some(Self::Rgb),
            "YCBCR" | "YCC" => Some(Self::YCbCr),
            "CMYK" => Some(Self::Cmyk),
            "YCCK" => Some(Self::Ycck),
            _ => None,
        }
    }

    pub const fn name(self) -> &'static str {
        match self {
            Self::Grayscale => "GRAYSCALE",
            Self::Rgb => "RGB",
            Self::YCbCr => "YCbCr",
            Self::Cmyk => "CMYK",
            Self::Ycck => "YCCK",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JpegComponent {
    pub id: u8,
    pub h: u8,
    pub v: u8,
    pub quant_table: u8,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JfifInfo {
    pub version: (u8, u8),
    pub units: u8,
    pub x_density: u16,
    pub y_density: u16,
    pub thumbnail: (u8, u8),
}

/// JPEG 헤더 마커를 스캔해 수집한 해상도, 컴포넌트, 양자화 테이블 및 프로파일 정보입니다.
#[derive(Debug, Clone)]
pub struct JpegHeader {
    pub width: usize,
    pub height: usize,
    pub precision: u8,
    pub progressive: bool,
    pub lossless: bool,
    pub arithmetic: bool,
    pub components: Vec<JpegComponent>,
    pub colorspace: JpegColorspace,
    pub adobe_transform: Option<u8>,
    pub jfif: Option<JfifInfo>,
    pub quant_tables: [Option<[u16; 64]>; 4],
    pub restart_interval: u16,
    pub profiles: Vec<(String, Vec<u8>)>,
    pub comment: Option<String>,
}

impl JpegHeader {
    pub fn sampling_factor(&self) -> String {
        self.components
            .iter()
            .map(|c| format!("{}x{}", c.h, c.v))
            .collect::<Vec<_>>()
            .join(",")
    }

    pub fn out_colorspace_value(&self, raw_ycbcr: bool) -> u8 {
        match self.components.len() {
            1 => 1,
            3 if raw_ycbcr => 3,
            3 => 2,
            _ => 4,
        }
    }

    pub fn estimated_quality(&self) -> Option<u8> {
        estimate_quality(&self.quant_tables)
    }
}

pub fn is_jpeg(bytes: &[u8]) -> bool {
    bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF
}

fn be_u16(bytes: &[u8]) -> u16 {
    u16::from_be_bytes([bytes[0], bytes[1]])
}

fn push_profile(header: &mut JpegHeader, name: &str, data: Vec<u8>) {
    if let Some((_, existing)) = header.profiles.iter_mut().find(|(n, _)| n == name) {
        existing.extend_from_slice(&data);
    } else {
        header.profiles.push((name.to_string(), data));
    }
}

pub fn parse_header(bytes: &[u8]) -> Result<JpegHeader> {
    if bytes.len() < 4 {
        return Err(Error::CorruptImage("JPEG data is too short".into()));
    }
    if !is_jpeg(bytes) {
        return Err(Error::UnsupportedFormat(
            "not a JPEG image (missing SOI marker)".into(),
        ));
    }
    let mut header = JpegHeader {
        width: 0,
        height: 0,
        precision: 8,
        progressive: false,
        lossless: false,
        arithmetic: false,
        components: Vec::new(),
        colorspace: JpegColorspace::YCbCr,
        adobe_transform: None,
        jfif: None,
        quant_tables: [None; 4],
        restart_interval: 0,
        profiles: Vec::new(),
        comment: None,
    };
    let mut icc_chunks: BTreeMap<u8, Vec<u8>> = BTreeMap::new();
    let mut icc_count = 0usize;
    let mut comments: Vec<Vec<u8>> = Vec::new();
    let mut seen_sof = false;
    let mut pos = 2usize;

    loop {
        while pos < bytes.len() && bytes[pos] != 0xFF {
            pos += 1;
        }
        while pos < bytes.len() && bytes[pos] == 0xFF {
            pos += 1;
        }
        if pos >= bytes.len() {
            return Err(Error::CorruptImage(
                "truncated JPEG: start of scan not found".into(),
            ));
        }
        let marker = bytes[pos];
        pos += 1;
        match marker {
            0x01 | 0xD0..=0xD8 => continue,
            MARKER_EOI => {
                return Err(Error::CorruptImage(
                    "truncated JPEG: reached end of image before start of scan".into(),
                ));
            }
            MARKER_SOS => break,
            _ => {}
        }
        if pos + 2 > bytes.len() {
            return Err(Error::CorruptImage(format!(
                "truncated JPEG: marker 0xFF{marker:02X} lacks a length"
            )));
        }
        let length = be_u16(&bytes[pos..]) as usize;
        if length < 2 {
            return Err(Error::CorruptImage(format!(
                "invalid length {length} for marker 0xFF{marker:02X}"
            )));
        }
        let start = pos + 2;
        let end = start + (length - 2);
        if end > bytes.len() {
            return Err(Error::CorruptImage(format!(
                "truncated JPEG: marker 0xFF{marker:02X} extends past end of data"
            )));
        }
        let payload = &bytes[start..end];
        pos = end;

        match marker {
            0xC0 | 0xC1 | 0xC2 | 0xC3 | 0xC5 | 0xC6 | 0xC7 | 0xC9 | 0xCA | 0xCB | 0xCD | 0xCE
            | 0xCF => {
                if seen_sof {
                    return Err(Error::CorruptImage("duplicate start of frame".into()));
                }
                seen_sof = true;
                parse_sof(payload, marker, &mut header)?;
            }
            MARKER_DAC => header.arithmetic = true,
            MARKER_DQT => parse_dqt(payload, &mut header)?,
            MARKER_DRI => {
                if payload.len() >= 2 {
                    header.restart_interval = be_u16(payload);
                }
            }
            0xE0 => {
                if payload.len() >= 14 && &payload[..5] == b"JFIF\0" {
                    header.jfif = Some(JfifInfo {
                        version: (payload[5], payload[6]),
                        units: payload[7],
                        x_density: be_u16(&payload[8..]),
                        y_density: be_u16(&payload[10..]),
                        thumbnail: (payload[12], payload[13]),
                    });
                } else if !payload.is_empty() {
                    push_profile(&mut header, "app0", payload.to_vec());
                }
            }
            0xEE => {
                if payload.len() >= 12 && &payload[..5] == b"Adobe" {
                    header.adobe_transform = Some(payload[11]);
                }
            }
            0xE1 => {
                if payload.starts_with(EXIF_HEADER) {
                    push_profile(&mut header, "exif", payload.to_vec());
                } else if payload.starts_with(XMP_HEADER) {
                    push_profile(&mut header, "xmp", payload[XMP_HEADER.len()..].to_vec());
                } else {
                    push_profile(&mut header, "app1", payload.to_vec());
                }
            }
            0xE2 => {
                if payload.len() > 14 && payload.starts_with(ICC_HEADER) {
                    let seq = payload[12];
                    icc_count = usize::max(icc_count, payload[13] as usize);
                    icc_chunks
                        .entry(seq)
                        .or_default()
                        .extend_from_slice(&payload[14..]);
                } else if payload.starts_with(b"MPF\0") {
                    push_profile(&mut header, "mpf", payload.to_vec());
                }
            }
            0xED => {
                if payload.starts_with(b"Photoshop 3.0\0") {
                    push_profile(&mut header, "8bim", payload[14..].to_vec());
                }
            }
            0xE3..=0xEC | 0xEF => {
                let name = format!("app{}", marker - 0xE0);
                push_profile(&mut header, &name, payload.to_vec());
            }
            MARKER_COM => comments.push(payload.to_vec()),
            _ => {}
        }
    }
    if !seen_sof {
        return Err(Error::CorruptImage(
            "JPEG start of scan appears before start of frame".into(),
        ));
    }
    if header.width == 0 || header.height == 0 {
        return Err(Error::InvalidDimensions {
            width: header.width,
            height: header.height,
        });
    }
    if !icc_chunks.is_empty()
        && icc_count > 0
        && icc_count < 255
        && (1..=icc_count as u8).all(|seq| icc_chunks.contains_key(&seq))
    {
        let mut icc = Vec::new();
        for seq in 1..=icc_count as u8 {
            icc.extend_from_slice(&icc_chunks[&seq]);
        }
        push_profile(&mut header, "icc", icc);
    }
    if !comments.is_empty() {
        let joined = comments.concat();
        header.comment = Some(String::from_utf8_lossy(&joined).into_owned());
    }
    header.colorspace = classify_colorspace(&header);
    Ok(header)
}

fn classify_colorspace(header: &JpegHeader) -> JpegColorspace {
    match header.components.len() {
        1 => JpegColorspace::Grayscale,
        3 => {
            let ids = header.components.iter().map(|c| c.id).collect::<Vec<_>>();
            match header.adobe_transform {
                Some(0) => JpegColorspace::Rgb,
                Some(1) => JpegColorspace::YCbCr,
                _ if ids == *b"RGB" => JpegColorspace::Rgb,
                _ => JpegColorspace::YCbCr,
            }
        }
        _ => match header.adobe_transform {
            Some(2) => JpegColorspace::Ycck,
            _ => JpegColorspace::Cmyk,
        },
    }
}

fn parse_sof(payload: &[u8], marker: u8, header: &mut JpegHeader) -> Result<()> {
    if payload.len() < 6 {
        return Err(Error::CorruptImage("start of frame is too short".into()));
    }
    header.precision = payload[0];
    header.height = be_u16(&payload[1..]) as usize;
    header.width = be_u16(&payload[3..]) as usize;
    let count = payload[5] as usize;
    if count == 0 || payload.len() < 6 + count * 3 {
        return Err(Error::CorruptImage(format!(
            "start of frame declares {count} components but is truncated"
        )));
    }
    header.components = (0..count)
        .map(|i| {
            let base = 6 + i * 3;
            let hv = payload[base + 1];
            JpegComponent {
                id: payload[base],
                h: hv >> 4,
                v: hv & 0x0F,
                quant_table: payload[base + 2],
            }
        })
        .collect();
    match marker {
        0xC2 | 0xCA => header.progressive = true,
        0xC3 | 0xCB => header.lossless = true,
        _ => {}
    }
    if matches!(marker, 0xC5..=0xC7 | 0xC9..=0xCB | 0xCD..=0xCF) {
        header.arithmetic = true;
    }
    Ok(())
}

fn parse_dqt(payload: &[u8], header: &mut JpegHeader) -> Result<()> {
    let mut pos = 0;
    while pos < payload.len() {
        let spec = payload[pos];
        pos += 1;
        let precision = spec >> 4;
        let id = (spec & 0x0F) as usize;
        if id > 3 || precision > 1 {
            return Err(Error::CorruptImage(format!(
                "unsupported quantization table spec 0x{spec:02X}"
            )));
        }
        let bytes = 64 << precision;
        if pos + bytes > payload.len() {
            return Err(Error::CorruptImage(
                "quantization table extends past end of marker".into(),
            ));
        }
        let mut natural = [0u16; 64];
        for (zig, slot) in ZIGZAG.iter().enumerate() {
            natural[*slot] = if precision == 0 {
                payload[pos + zig] as u16
            } else {
                be_u16(&payload[pos + zig * 2..])
            };
        }
        header.quant_tables[id] = Some(natural);
        pos += bytes;
    }
    Ok(())
}

const HASH_BOTH: [i64; 101] = [
    1020, 1015, 932, 848, 780, 735, 702, 679, 660, 645, 632, 623, 613, 607, 600, 594, 589, 585,
    581, 571, 555, 542, 529, 514, 494, 474, 457, 439, 424, 410, 397, 386, 373, 364, 351, 341, 334,
    324, 317, 309, 299, 294, 287, 279, 274, 267, 262, 257, 251, 247, 243, 237, 232, 227, 222, 217,
    213, 207, 202, 198, 192, 188, 183, 177, 173, 168, 163, 157, 153, 148, 143, 139, 132, 128, 125,
    119, 115, 108, 104, 99, 94, 90, 84, 79, 74, 70, 64, 59, 55, 49, 45, 40, 34, 30, 25, 20, 15, 11,
    6, 4, 0,
];

const SUMS_BOTH: [i64; 101] = [
    32640, 32635, 32266, 31495, 30665, 29804, 29146, 28599, 28104, 27670, 27225, 26725, 26210,
    25716, 25240, 24789, 24373, 23946, 23572, 22846, 21801, 20842, 19949, 19121, 18386, 17651,
    16998, 16349, 15800, 15247, 14783, 14321, 13859, 13535, 13081, 12702, 12423, 12056, 11779,
    11513, 11135, 10955, 10676, 10392, 10208, 9928, 9747, 9564, 9369, 9193, 9017, 8822, 8639, 8458,
    8270, 8084, 7896, 7710, 7527, 7347, 7156, 6977, 6788, 6607, 6422, 6236, 6054, 5867, 5684, 5495,
    5305, 5128, 4945, 4751, 4638, 4442, 4248, 4065, 3888, 3698, 3509, 3326, 3139, 2957, 2775, 2586,
    2405, 2216, 2037, 1846, 1666, 1483, 1297, 1109, 927, 735, 554, 375, 201, 128, 0,
];

const HASH_SINGLE: [i64; 101] = [
    510, 505, 422, 380, 355, 338, 326, 318, 311, 305, 300, 297, 293, 291, 288, 286, 284, 283, 281,
    280, 279, 278, 277, 273, 262, 251, 243, 233, 225, 218, 211, 205, 198, 193, 186, 181, 177, 172,
    168, 164, 158, 156, 152, 148, 145, 142, 139, 136, 133, 131, 129, 126, 123, 120, 118, 115, 113,
    110, 107, 105, 102, 100, 97, 94, 92, 89, 87, 83, 81, 79, 76, 74, 70, 68, 66, 63, 61, 57, 55,
    52, 50, 48, 44, 42, 39, 37, 34, 31, 29, 26, 24, 21, 18, 16, 13, 11, 8, 6, 3, 2, 0,
];

const SUMS_SINGLE: [i64; 101] = [
    16320, 16315, 15946, 15277, 14655, 14073, 13623, 13230, 12859, 12560, 12240, 11861, 11456,
    11081, 10714, 10360, 10027, 9679, 9368, 9056, 8680, 8331, 7995, 7668, 7376, 7084, 6823, 6562,
    6345, 6125, 5939, 5756, 5571, 5421, 5240, 5086, 4976, 4829, 4719, 4616, 4463, 4393, 4280, 4166,
    4092, 3980, 3909, 3835, 3755, 3688, 3621, 3541, 3467, 3396, 3323, 3247, 3170, 3096, 3021, 2952,
    2874, 2804, 2727, 2657, 2583, 2509, 2437, 2362, 2290, 2211, 2136, 2068, 1996, 1915, 1858, 1773,
    1692, 1620, 1552, 1477, 1398, 1326, 1251, 1179, 1109, 1031, 961, 884, 814, 736, 667, 592, 518,
    441, 369, 292, 221, 151, 86, 64, 0,
];

fn lookup_quality(qvalue: i64, sum: i64, hash: &[i64; 101], sums: &[i64; 101]) -> Option<u8> {
    for i in 0..100 {
        if qvalue < hash[i] && sum < sums[i] {
            continue;
        }
        if (qvalue <= hash[i] && sum <= sums[i]) || i >= 50 {
            return Some(i as u8 + 1);
        }
        return None;
    }
    None
}

pub fn estimate_quality(tables: &[Option<[u16; 64]>; 4]) -> Option<u8> {
    let sum: i64 = tables
        .iter()
        .flatten()
        .map(|t| t.iter().map(|&v| i64::from(v)).sum::<i64>())
        .sum();
    let luma = tables[0]?;
    match tables[1] {
        Some(chroma) => {
            let qvalue = i64::from(luma[2])
                + i64::from(luma[53])
                + i64::from(chroma[0])
                + i64::from(chroma[63]);
            lookup_quality(qvalue, sum, &HASH_BOTH, &SUMS_BOTH)
        }
        None => {
            let qvalue = i64::from(luma[2]) + i64::from(luma[53]);
            lookup_quality(qvalue, sum, &HASH_SINGLE, &SUMS_SINGLE)
        }
    }
}

pub fn push_marker(out: &mut Vec<u8>, marker: u8, payload: &[u8]) {
    out.extend_from_slice(&[0xFF, marker]);
    out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
    out.extend_from_slice(payload);
}

pub fn icc_payloads(icc: &[u8]) -> Vec<Vec<u8>> {
    icc.chunks(65519)
        .enumerate()
        .map(|(index, chunk)| {
            let mut payload = Vec::with_capacity(ICC_HEADER.len() + 2 + chunk.len());
            payload.extend_from_slice(ICC_HEADER);
            payload.push((index + 1) as u8);
            payload.push(icc.len().div_ceil(65519) as u8);
            payload.extend_from_slice(chunk);
            payload
        })
        .collect()
}

pub fn exif_payload(exif: &[u8]) -> Vec<u8> {
    if exif.starts_with(EXIF_HEADER) {
        exif.to_vec()
    } else {
        let mut payload = EXIF_HEADER.to_vec();
        payload.extend_from_slice(exif);
        payload
    }
}

pub fn xmp_payload(xmp: &[u8]) -> Vec<u8> {
    let mut payload = XMP_HEADER.to_vec();
    payload.extend_from_slice(xmp);
    payload
}

pub fn photoshop_payload(name: &str, data: &[u8]) -> Vec<u8> {
    let mut payload = b"Photoshop 3.0\0".to_vec();
    if name.eq_ignore_ascii_case("8bim") && data.starts_with(b"8BIM") {
        payload.extend_from_slice(data);
        return payload;
    }
    payload.extend_from_slice(b"8BIM");
    payload.extend_from_slice(&[0x04, 0x04, 0, 0]);
    payload.extend_from_slice(&(data.len() as u32).to_be_bytes());
    payload.extend_from_slice(data);
    if data.len() % 2 == 1 {
        payload.push(0);
    }
    payload
}

pub fn insert_com_markers(jpeg: &[u8], comment: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(jpeg.len() + comment.len() + 16);
    if jpeg.len() < 2 {
        out.extend_from_slice(jpeg);
        return out;
    }
    let mut pos = 2usize;
    out.extend_from_slice(&jpeg[..2]);
    while pos + 4 <= jpeg.len() && jpeg[pos] == 0xFF && matches!(jpeg[pos + 1], 0xE0 | 0xEE) {
        let length = be_u16(&jpeg[pos + 2..]) as usize;
        let end = pos + 2 + length;
        if end > jpeg.len() {
            break;
        }
        out.extend_from_slice(&jpeg[pos..end]);
        pos = end;
    }
    for chunk in comment.as_bytes().chunks(MAX_SEGMENT_PAYLOAD) {
        push_marker(&mut out, MARKER_COM, chunk);
    }
    out.extend_from_slice(&jpeg[pos..]);
    out
}

pub fn extract_8bim_resources(profile: &[u8]) -> Vec<(u16, &[u8])> {
    let mut resources = Vec::new();
    let mut pos = 0;
    while pos + 8 <= profile.len() && &profile[pos..pos + 4] == b"8BIM" {
        let id = be_u16(&profile[pos + 4..]);
        let name_len = profile[pos + 6] as usize;
        pos += 7;
        if pos + name_len > profile.len() {
            break;
        }
        pos += name_len;
        if name_len.is_multiple_of(2) {
            pos += 1;
        }
        if pos + 4 > profile.len() {
            break;
        }
        let len = u32::from_be_bytes([
            profile[pos],
            profile[pos + 1],
            profile[pos + 2],
            profile[pos + 3],
        ]) as usize;
        pos += 4;
        if pos.checked_add(len).is_none_or(|end| end > profile.len()) {
            break;
        }
        resources.push((id, &profile[pos..pos + len]));
        pos += len;
        if len % 2 == 1 {
            pos += 1;
        }
    }
    resources
}

#[cfg(test)]
mod tests {
    use super::*;

    fn jfif_payload(x_density: u16, y_density: u16, units: u8) -> Vec<u8> {
        let mut payload = Vec::with_capacity(14);
        payload.extend_from_slice(b"JFIF\0");
        payload.extend_from_slice(&[1, 2, units]);
        payload.extend_from_slice(&x_density.to_be_bytes());
        payload.extend_from_slice(&y_density.to_be_bytes());
        payload.extend_from_slice(&[0, 0]);
        payload
    }

    #[test]
    fn signature_rejects_short_and_foreign_buffers() {
        assert!(is_jpeg(b"\xFF\xD8\xFF\xE0"));
        assert!(!is_jpeg(b"\xFF\xD8"));
        assert!(!is_jpeg(b""));
        assert!(!is_jpeg(b"\xFF\xD9\xFF"));
        assert!(!is_jpeg(b"\x89PNG\r\n\x1A\n"));
    }

    #[test]
    fn header_parser_rejects_truncated_input() {
        assert!(matches!(parse_header(b""), Err(Error::CorruptImage(_))));
        assert!(matches!(
            parse_header(b"\xFF\xD8\xFF"),
            Err(Error::CorruptImage(_))
        ));
        assert!(matches!(
            parse_header(b"\xFF\xD8\xFF\xE0\x00"),
            Err(Error::CorruptImage(_))
        ));
        assert!(matches!(
            parse_header(b"\x89PNG\r\n\x1A\n\x00\x00"),
            Err(Error::UnsupportedFormat(_))
        ));
    }

    fn sample_sof(width: u16, height: u16) -> Vec<u8> {
        let mut bytes = vec![0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x11, 8];
        bytes.extend_from_slice(&height.to_be_bytes());
        bytes.extend_from_slice(&width.to_be_bytes());
        bytes.extend_from_slice(&[3, 1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        bytes.extend_from_slice(&[0xFF, 0xDA, 0x00, 0x08, 1, 1, 0, 0, 63, 0]);
        bytes
    }

    #[test]
    fn header_parser_extracts_geometry_sampling_and_rejects_zero_dimensions() {
        let header = parse_header(&sample_sof(70, 46)).unwrap();
        assert_eq!((header.width, header.height), (70, 46));
        assert_eq!(header.colorspace, JpegColorspace::YCbCr);
        assert_eq!(header.sampling_factor(), "2x2,1x1,1x1");
        assert_eq!(header.out_colorspace_value(false), 2);

        let zero = parse_header(&sample_sof(0, 46));
        assert!(matches!(
            zero,
            Err(Error::InvalidDimensions {
                width: 0,
                height: 46
            })
        ));
    }

    #[test]
    fn zigzag_tables_are_converted_to_natural_order() {
        let mut zigzag = [0u16; 64];
        for (i, slot) in ZIGZAG.iter().enumerate() {
            zigzag[*slot] = i as u16;
        }
        let mut payload = vec![0u8];
        payload.extend((0..64).map(|i| i as u8));
        let mut header = JpegHeader {
            width: 1,
            height: 1,
            precision: 8,
            progressive: false,
            lossless: false,
            arithmetic: false,
            components: vec![],
            colorspace: JpegColorspace::Grayscale,
            adobe_transform: None,
            jfif: None,
            quant_tables: [None; 4],
            restart_interval: 0,
            profiles: vec![],
            comment: None,
        };
        parse_dqt(&payload, &mut header).unwrap();
        assert_eq!(header.quant_tables[0], Some(zigzag));
    }

    #[test]
    fn quality_estimation_matches_libjpeg_tables() {
        const LUMA: [u16; 64] = [
            16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57,
            69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55,
            64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100,
            103, 99,
        ];
        const CHROMA: [u16; 64] = [
            17, 18, 24, 47, 99, 99, 99, 99, 18, 21, 26, 66, 99, 99, 99, 99, 24, 26, 56, 99, 99, 99,
            99, 99, 47, 66, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
            99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99, 99,
        ];
        for quality in [1u8, 25, 50, 75, 85, 92, 95, 100] {
            let scale = if quality < 50 {
                5000 / u32::from(quality)
            } else {
                200 - u32::from(quality) * 2
            };
            let scaled = |table: &[u16; 64]| {
                let mut out = [0u16; 64];
                for (i, &v) in table.iter().enumerate() {
                    out[i] = (((u32::from(v) * scale + 50) / 100).clamp(1, 255)) as u16;
                }
                out
            };
            let tables = [Some(scaled(&LUMA)), Some(scaled(&CHROMA)), None, None];
            assert_eq!(
                estimate_quality(&tables),
                Some(quality),
                "quality {quality} not recognized"
            );
        }
        assert_eq!(
            estimate_quality(&[Some(scaled_single()), None, None, None]),
            Some(75)
        );
    }

    fn scaled_single() -> [u16; 64] {
        const LUMA: [u16; 64] = [
            16, 11, 10, 16, 24, 40, 51, 61, 12, 12, 14, 19, 26, 58, 60, 55, 14, 13, 16, 24, 40, 57,
            69, 56, 14, 17, 22, 29, 51, 87, 80, 62, 18, 22, 37, 56, 68, 109, 103, 77, 24, 35, 55,
            64, 81, 104, 113, 92, 49, 64, 78, 87, 103, 121, 120, 101, 72, 92, 95, 98, 112, 100,
            103, 99,
        ];
        let mut out = [0u16; 64];
        for (i, &v) in LUMA.iter().enumerate() {
            out[i] = (((u32::from(v) * 50 + 50) / 100).clamp(1, 255)) as u16;
        }
        out
    }

    #[test]
    fn segment_writers_roundtrip() {
        let icc = vec![7u8; 70000];
        let payloads = icc_payloads(&icc);
        assert_eq!(payloads.len(), 2);
        assert_eq!(payloads[0][12], 1);
        assert_eq!(payloads[1][12], 2);
        assert_eq!(payloads[1][13], 2);
        assert_eq!(payloads[1].len(), 14 + 70000 - 65519);

        let exif = exif_payload(b"II*\0");
        assert!(exif.starts_with(b"Exif\0\0II*\0"));
        assert_eq!(exif_payload(&exif), exif);

        let iptc = photoshop_payload("iptc", b"abc");
        assert!(iptc.starts_with(b"Photoshop 3.0\0"));
        assert_eq!(&iptc[14..26], b"8BIM\x04\x04\0\0\0\0\0\x03");
        assert_eq!(iptc.len(), 26 + 4);

        let jpeg = {
            let mut bytes = vec![0xFF, 0xD8];
            push_marker(&mut bytes, 0xE0, &jfif_payload(72, 72, 0));
            push_marker(&mut bytes, 0xEE, b"Adobe\0\0\0\0\0\0\x02");
            push_marker(&mut bytes, 0xDB, &[0u8; 65]);
            push_marker(&mut bytes, 0xC0, &[8, 0, 1, 0, 1, 1, 1, 0x11, 0]);
            push_marker(&mut bytes, 0xDA, &[1, 1, 0, 0, 63, 0]);
            bytes.push(0xFF);
            bytes.push(0xD9);
            bytes
        };
        let with_comment = insert_com_markers(&jpeg, "hello");
        let header = parse_header(&with_comment).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(header.comment.as_deref(), Some("hello"));
        assert_eq!(header.adobe_transform, Some(2));
        assert_eq!(header.jfif.map(|j| j.units), Some(0));
    }
}
