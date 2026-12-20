//! TIFF 기반 EXIF 메타데이터 블록의 파싱, 태그 생성, 방향(Orientation) 및 해상도 동기화를 제공합니다.

use std::collections::HashSet;

use crate::image::{Orientation, Resolution, ResolutionUnit};

const EXIF_HEADER: &[u8; 6] = b"Exif\0\0";
/// TIFF 태그 포맷 코드(1~12)별 단일 요소 바이트 크기 테이블입니다.
const FORMAT_BYTES: [usize; 13] = [0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8];
const TAG_IMAGE_WIDTH: u16 = 0x0100;
const TAG_IMAGE_LENGTH: u16 = 0x0101;
const TAG_ORIENTATION: u16 = 0x0112;
const TAG_X_RESOLUTION: u16 = 0x011a;
const TAG_Y_RESOLUTION: u16 = 0x011b;
const TAG_RESOLUTION_UNIT: u16 = 0x0128;
const TAG_EXIF_OFFSET: u16 = 0x8769;
const TAG_INTEROP_OFFSET: u16 = 0xa005;
const TAG_PIXEL_X_DIMENSION: u16 = 0xa002;
const TAG_PIXEL_Y_DIMENSION: u16 = 0xa003;
const MAX_DIRECTORY_STACK: usize = 16;

/// TIFF/EXIF 바이트 순서(리틀 엔디안 `"II"` 또는 빅 엔디안 `"MM"`)입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endian {
    Little,
    Big,
}

impl Endian {
    pub fn read_u16(self, bytes: &[u8]) -> u16 {
        match self {
            Self::Little => u16::from_le_bytes([bytes[0], bytes[1]]),
            Self::Big => u16::from_be_bytes([bytes[0], bytes[1]]),
        }
    }

    pub fn read_u32(self, bytes: &[u8]) -> u32 {
        let arr = [bytes[0], bytes[1], bytes[2], bytes[3]];
        match self {
            Self::Little => u32::from_le_bytes(arr),
            Self::Big => u32::from_be_bytes(arr),
        }
    }

    pub fn write_u16(self, value: u16, out: &mut [u8]) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        out[..2].copy_from_slice(&bytes);
    }

    pub fn write_u32(self, value: u32, out: &mut [u8]) {
        let bytes = match self {
            Self::Little => value.to_le_bytes(),
            Self::Big => value.to_be_bytes(),
        };
        out[..4].copy_from_slice(&bytes);
    }
}

/// 파싱된 개별 EXIF IFD 태그 항목입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExifEntry {
    pub tag: u16,
    pub format: u16,
    pub count: u32,
    pub value_offset: usize,
}

/// EXIF 프로파일에서 추출한 엔디안, TIFF 본문 시작 위치 및 태그 목록입니다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExifData {
    pub endian: Endian,
    pub tiff_offset: usize,
    pub entries: Vec<ExifEntry>,
}

/// EXIF 프로파일 바이트에서 TIFF 헤더(`"II"` 또는 `"MM"`)가 시작되는 오프셋을 찾습니다.
pub fn tiff_offset(profile: &[u8]) -> Option<usize> {
    let starts_with_tiff = profile.len() >= 4
        && ((profile[0] == b'I' && profile[1] == b'I')
            || (profile[0] == b'M' && profile[1] == b'M'));
    if starts_with_tiff {
        return Some(0);
    }
    profile
        .windows(EXIF_HEADER.len())
        .position(|w| w == EXIF_HEADER)
        .map(|pos| pos + EXIF_HEADER.len())
        .filter(|&off| off + 8 <= profile.len())
}

fn parse_tiff(tiff: &[u8]) -> Option<(Endian, usize)> {
    if tiff.len() < 8 {
        return None;
    }
    let endian = match &tiff[0..2] {
        b"II" => Endian::Little,
        b"MM" => Endian::Big,
        _ => return None,
    };
    if endian.read_u16(&tiff[2..4]) != 0x002a {
        return None;
    }
    let ifd0 = endian.read_u32(&tiff[4..8]) as usize;
    Some((endian, ifd0))
}

/// EXIF 프로파일 바이트를 안전하게 순회하며 모든 IFD 엔트리를 파싱합니다(순환 참조 및 손상 포인터 방어 포함).
pub fn parse(profile: &[u8]) -> Option<ExifData> {
    let tiff_offset = tiff_offset(profile)?;
    let tiff = &profile[tiff_offset..];
    let (endian, ifd0) = parse_tiff(tiff)?;
    let mut entries = Vec::new();
    let mut visited_dirs: HashSet<usize> = HashSet::new();
    let mut queue: Vec<(usize, bool)> = vec![(ifd0, true)];
    while let Some((dir, is_ifd0)) = queue.pop() {
        if !visited_dirs.insert(dir) || dir + 6 > tiff.len() {
            continue;
        }
        let count = endian.read_u16(&tiff[dir..dir + 2]) as usize;
        let table_end = dir + 2 + count * 12;
        if count == 0 || table_end + 4 > tiff.len() {
            continue;
        }
        for index in 0..count {
            let entry = dir + 2 + index * 12;
            let tag = endian.read_u16(&tiff[entry..entry + 2]);
            let format = endian.read_u16(&tiff[entry + 2..entry + 4]);
            let count = endian.read_u32(&tiff[entry + 4..entry + 8]);
            let size = FORMAT_BYTES
                .get(format as usize)
                .copied()
                .unwrap_or(0)
                .checked_mul(count as usize)?;
            let inline = size <= 4;
            let value_offset = if inline {
                entry + 8
            } else {
                let offset = endian.read_u32(&tiff[entry + 8..entry + 12]) as usize;
                if offset.checked_add(size).is_none_or(|end| end > tiff.len()) {
                    continue;
                }
                offset
            };
            entries.push(ExifEntry {
                tag,
                format,
                count,
                value_offset,
            });
            if is_ifd0 && (tag == TAG_EXIF_OFFSET || tag == TAG_INTEROP_OFFSET) && format == 4 {
                let target = endian.read_u32(&tiff[value_offset..value_offset + 4]) as usize;
                if target != 0 {
                    queue.push((target, false));
                }
            }
        }
        if is_ifd0 {
            let next = endian.read_u32(&tiff[table_end..table_end + 4]) as usize;
            if next != 0 {
                queue.push((next, false));
            }
        }
    }
    Some(ExifData {
        endian,
        tiff_offset,
        entries,
    })
}

impl ExifData {
    pub fn find(&self, tag: u16) -> Option<ExifEntry> {
        self.entries.iter().copied().find(|e| e.tag == tag)
    }

    pub fn value_u32(&self, profile: &[u8], entry: ExifEntry) -> Option<u32> {
        let bytes = &profile[self.tiff_offset..];
        match (entry.format, entry.count) {
            (3, 1) => Some(u32::from(
                self.endian
                    .read_u16(bytes.get(entry.value_offset..entry.value_offset + 2)?),
            )),
            (4, 1) => Some(
                self.endian
                    .read_u32(bytes.get(entry.value_offset..entry.value_offset + 4)?),
            ),
            _ => None,
        }
    }
}

pub fn read_orientation(profile: &[u8]) -> Option<Orientation> {
    let data = parse(profile)?;
    let entry = data.find(TAG_ORIENTATION)?;
    let value = data.value_u32(profile, entry)?;
    Some(Orientation::from_exif(value as u16))
}

fn write_dimension(
    endian: Endian,
    dimension: usize,
    format: u16,
    components: u32,
    entry: usize,
    value: usize,
    bytes: &mut [u8],
) {
    if components != 1 || !matches!(format, 3 | 4) {
        return;
    }
    if format == 3 && dimension <= u16::MAX as usize {
        endian.write_u16(dimension as u16, &mut bytes[value..value + 2]);
        return;
    }
    let Some(dimension) = u32::try_from(dimension).ok() else {
        return;
    };
    if format == 3 {
        endian.write_u16(4, &mut bytes[entry + 2..entry + 4]);
    }
    endian.write_u32(dimension, &mut bytes[value..value + 4]);
}

fn exif_resolution(value: f64) -> u32 {
    if value.is_nan() || value <= 0.0 {
        0
    } else {
        (value + 0.5) as u32
    }
}

pub fn sync_exif_profile(
    profile: &mut [u8],
    width: usize,
    height: usize,
    resolution: Resolution,
    orientation: Orientation,
) -> bool {
    let Some(base) = tiff_offset(profile) else {
        return false;
    };
    let Some((endian, ifd0_offset)) = parse_tiff(&profile[base..]) else {
        return false;
    };
    let length = profile.len() - base;
    if ifd0_offset >= length {
        return false;
    }
    let unit_value = match resolution.unit {
        ResolutionUnit::Undefined => 1u32,
        ResolutionUnit::PixelsPerInch => 2,
        ResolutionUnit::PixelsPerCentimeter => 3,
    };
    let mut stack: Vec<(usize, usize)> = vec![(ifd0_offset, 0)];
    let mut exif_directory: Option<usize> = None;
    let mut visited: HashSet<usize> = HashSet::new();

    while let Some((directory, start_entry)) = stack.pop() {
        if directory + 6 > length {
            continue;
        }
        let directory_length = length - directory;
        let number_entries = endian.read_u16(&profile[base + directory..]) as usize;
        if number_entries > (directory_length - 6) / 12 {
            continue;
        }
        let mut entry = start_entry;
        while entry < number_entries {
            entry += 1;
            let q = directory + 2 + (entry - 1) * 12;
            if q + 12 > length {
                break;
            }
            if !visited.insert(q) {
                break;
            }
            let abs = base + q;
            let tag = endian.read_u16(&profile[abs..]);
            let format = endian.read_u16(&profile[abs + 2..]);
            if !(1..=12).contains(&format) {
                break;
            }
            let components = endian.read_u32(&profile[abs + 4..]);
            if components > i32::MAX as u32 {
                break;
            }
            let unit_size = FORMAT_BYTES[format as usize];
            if unit_size != 0 && components as usize > length / unit_size {
                continue;
            }
            let number_bytes = components as usize * unit_size;
            let value = if number_bytes <= 4 {
                q + 8
            } else {
                let offset = endian.read_u32(&profile[abs + 8..]) as usize;
                if offset > length || number_bytes > length - offset {
                    continue;
                }
                offset
            };
            let value_abs = base + value;
            let in_ifd0 = directory == ifd0_offset;
            match tag {
                TAG_IMAGE_WIDTH | TAG_IMAGE_LENGTH => {
                    if in_ifd0 {
                        let dimension = if tag == TAG_IMAGE_WIDTH {
                            width
                        } else {
                            height
                        };
                        write_dimension(
                            endian, dimension, format, components, abs, value_abs, profile,
                        );
                    }
                }
                TAG_PIXEL_X_DIMENSION | TAG_PIXEL_Y_DIMENSION => {
                    if Some(directory) == exif_directory {
                        let dimension = if tag == TAG_PIXEL_X_DIMENSION {
                            width
                        } else {
                            height
                        };
                        write_dimension(
                            endian, dimension, format, components, abs, value_abs, profile,
                        );
                    }
                }
                TAG_X_RESOLUTION | TAG_Y_RESOLUTION => {
                    if in_ifd0 && format == 5 && components == 1 && value + 8 <= length {
                        let numerator = exif_resolution(if tag == TAG_X_RESOLUTION {
                            resolution.x
                        } else {
                            resolution.y
                        });
                        endian.write_u32(numerator, &mut profile[value_abs..value_abs + 4]);
                        endian.write_u32(1, &mut profile[value_abs + 4..value_abs + 8]);
                    }
                }
                TAG_ORIENTATION => {
                    if in_ifd0 && components == 1 {
                        let raw = orientation as u32;
                        if format == 4 {
                            endian.write_u32(raw, &mut profile[value_abs..value_abs + 4]);
                        } else if format == 3 {
                            endian.write_u16(raw as u16, &mut profile[value_abs..value_abs + 2]);
                        }
                    }
                }
                TAG_RESOLUTION_UNIT if in_ifd0 && components == 1 => {
                    if format == 4 {
                        endian.write_u32(unit_value, &mut profile[value_abs..value_abs + 4]);
                    } else if format == 3 {
                        endian.write_u16(unit_value as u16, &mut profile[value_abs..value_abs + 2]);
                    }
                }
                _ => {}
            }
            if (tag == TAG_EXIF_OFFSET || tag == TAG_INTEROP_OFFSET)
                && format == 4
                && components == 1
            {
                let target = endian.read_u32(&profile[value_abs..value_abs + 4]) as usize;
                if target < length.saturating_sub(1) && stack.len() < MAX_DIRECTORY_STACK - 2 {
                    if in_ifd0 && tag == TAG_EXIF_OFFSET {
                        exif_directory = Some(target);
                    }
                    stack.push((directory, entry));
                    stack.push((target, 0));
                    let next_ptr = directory + 2 + number_entries * 12;
                    if next_ptr + 4 <= length {
                        let next = endian.read_u32(&profile[base + next_ptr..]) as usize;
                        if next != 0 && next < length.saturating_sub(1) {
                            stack.push((next, 0));
                        }
                    }
                    break;
                }
            }
        }
    }
    true
}

pub fn ensure_exif_header(profile: &[u8]) -> Vec<u8> {
    if profile.starts_with(EXIF_HEADER) {
        return profile.to_vec();
    }
    let mut out = EXIF_HEADER.to_vec();
    out.extend_from_slice(profile);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiff_body(profile: &[u8]) -> &[u8] {
        tiff_offset(profile).map_or(profile, |off| &profile[off..])
    }

    fn build_profile(width: usize, height: usize, orientation: Orientation) -> Vec<u8> {
        let dim_format: u16 = if width > u16::MAX as usize || height > u16::MAX as usize {
            4
        } else {
            3
        };
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        let exif_ifd = 8 + 2 + 6 * 12 + 4;
        let resolution_offset = exif_ifd + 2 + 2 * 12 + 4;
        tiff.extend_from_slice(&6u16.to_le_bytes());
        fn push_entry(tiff: &mut Vec<u8>, tag: u16, format: u16, value: u32) {
            tiff.extend_from_slice(&tag.to_le_bytes());
            tiff.extend_from_slice(&format.to_le_bytes());
            tiff.extend_from_slice(&1u32.to_le_bytes());
            tiff.extend_from_slice(&value.to_le_bytes());
        }
        push_entry(&mut tiff, TAG_IMAGE_WIDTH, dim_format, width as u32);
        push_entry(&mut tiff, TAG_IMAGE_LENGTH, dim_format, height as u32);
        push_entry(&mut tiff, TAG_ORIENTATION, 3, orientation as u32);
        push_entry(&mut tiff, TAG_X_RESOLUTION, 5, resolution_offset as u32);
        push_entry(
            &mut tiff,
            TAG_Y_RESOLUTION,
            5,
            (resolution_offset + 8) as u32,
        );
        tiff.extend_from_slice(&TAG_EXIF_OFFSET.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&(exif_ifd as u32).to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        push_entry(&mut tiff, TAG_PIXEL_X_DIMENSION, 4, width as u32);
        push_entry(&mut tiff, TAG_PIXEL_Y_DIMENSION, 4, height as u32);
        tiff.extend_from_slice(&0u32.to_le_bytes());
        for value in [72u32, 1u32, 72u32, 1u32] {
            tiff.extend_from_slice(&value.to_le_bytes());
        }
        let mut out = EXIF_HEADER.to_vec();
        out.extend_from_slice(&tiff);
        out
    }

    fn entry_value(profile: &[u8], tag: u16) -> Option<u32> {
        let data = parse(profile)?;
        data.value_u32(profile, data.find(tag)?)
    }

    #[test]
    fn built_profile_parses_back_and_promotes_on_sync() {
        let profile = build_profile(70, 46, Orientation::RightTop);
        assert_eq!(entry_value(&profile, TAG_IMAGE_WIDTH), Some(70));
        assert_eq!(entry_value(&profile, TAG_IMAGE_LENGTH), Some(46));
        assert_eq!(entry_value(&profile, TAG_PIXEL_X_DIMENSION), Some(70));
        assert_eq!(entry_value(&profile, TAG_PIXEL_Y_DIMENSION), Some(46));
        assert_eq!(read_orientation(&profile), Some(Orientation::RightTop));

        let mut promoted = profile.clone();
        assert!(sync_exif_profile(
            &mut promoted,
            65536,
            1,
            Resolution::default(),
            Orientation::RightTop
        ));
        assert_eq!(entry_value(&promoted, TAG_IMAGE_WIDTH), Some(65536));
        assert_eq!(entry_value(&promoted, TAG_IMAGE_LENGTH), Some(1));
        assert_eq!(entry_value(&promoted, TAG_PIXEL_X_DIMENSION), Some(65536));

        let mut changed = profile.clone();
        assert!(sync_exif_profile(
            &mut changed,
            35,
            23,
            Resolution::default(),
            Orientation::Undefined
        ));
        assert_eq!(entry_value(&changed, TAG_IMAGE_WIDTH), Some(35));
        assert_eq!(entry_value(&changed, TAG_IMAGE_LENGTH), Some(23));
        assert_eq!(entry_value(&changed, TAG_PIXEL_Y_DIMENSION), Some(23));
        assert_eq!(entry_value(&changed, TAG_ORIENTATION), Some(0));
    }

    #[test]
    fn headerless_profile_gets_header_and_tiff_body_is_found() {
        let profile = build_profile(3, 2, Orientation::Undefined);
        let bare = tiff_body(&profile).to_vec();
        assert_eq!(tiff_offset(&bare), Some(0));
        assert_eq!(entry_value(&bare, TAG_IMAGE_WIDTH), Some(3));
        assert_eq!(ensure_exif_header(&bare), profile);
    }

    #[test]
    fn malformed_pointer_and_truncation_do_not_panic() {
        let mut profile = build_profile(1080, 1080, Orientation::Undefined);
        let data = parse(&profile).unwrap();
        let pointer = data.find(TAG_EXIF_OFFSET).unwrap();
        let mut corrupt = profile.clone();
        corrupt[pointer.value_offset..pointer.value_offset + 4]
            .copy_from_slice(&49u32.to_le_bytes());
        assert!(sync_exif_profile(
            &mut corrupt,
            35,
            23,
            Resolution::default(),
            Orientation::Undefined
        ));
        assert_eq!(entry_value(&corrupt, TAG_IMAGE_WIDTH), Some(35));

        profile.truncate(82.min(profile.len()));
        assert!(sync_exif_profile(
            &mut profile,
            35,
            23,
            Resolution::default(),
            Orientation::Undefined
        ));
        assert!(parse(&[]).is_none());
        assert!(parse(b"Exif\0\0garbage").is_none());
    }
}
