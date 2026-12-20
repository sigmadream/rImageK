//! 인메모리 바이트 버퍼(`Blob`) 입출력과 파일 매직 바이트 기반 이미지 포맷 감지 기능을 제공합니다.

use std::fs;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::error::Result;

/// 매직 바이트(파일 선두 시그니처)로 판별할 수 있는 이미지 파일 포맷 목록입니다.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ImageFormat {
    Pbm,
    Pgm,
    Ppm,
    Pam,
    Png,
    Jpeg,
    WebP,
    Gif,
    Tiff,
    Bmp,
    Unknown,
}

impl ImageFormat {
    /// PNM 계열 포맷(PBM, PGM, PPM, PAM)인지 여부를 반환합니다.
    pub fn is_pnm(self) -> bool {
        matches!(self, Self::Pbm | Self::Pgm | Self::Ppm | Self::Pam)
    }
}

/// 바이트 슬라이스 앞부분의 매직 바이트를 검사하여 이미지 포맷을 추정합니다.
pub fn detect_format(bytes: &[u8]) -> ImageFormat {
    // JPEG: SOI(0xFF 0xD8) 뒤에 마커 시작 바이트(0xFF)가 이어집니다.
    if bytes.len() >= 3 && bytes[0] == 0xFF && bytes[1] == 0xD8 && bytes[2] == 0xFF {
        return ImageFormat::Jpeg;
    }
    if bytes.len() >= 8 && &bytes[0..8] == b"\x89PNG\r\n\x1A\n" {
        return ImageFormat::Png;
    }
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return ImageFormat::WebP;
    }
    if bytes.len() >= 6 && (&bytes[0..6] == b"GIF87a" || &bytes[0..6] == b"GIF89a") {
        return ImageFormat::Gif;
    }
    // TIFF: 리틀 엔디안("II*\0") 또는 빅 엔디안("MM\0*") 헤더를 사용합니다.
    if bytes.len() >= 4 && ((&bytes[0..4] == b"II*\0") || (&bytes[0..4] == b"MM\0*")) {
        return ImageFormat::Tiff;
    }
    if bytes.len() >= 2 && &bytes[0..2] == b"BM" {
        return ImageFormat::Bmp;
    }
    // PNM 계열: 'P' + 버전 숫자('1'~'7') + 공백 또는 주석('#')으로 시작합니다.
    if bytes.len() >= 3 && bytes[0] == b'P' && (bytes[2].is_ascii_whitespace() || bytes[2] == b'#')
    {
        match bytes[1] {
            b'1' | b'4' => return ImageFormat::Pbm,
            b'2' | b'5' => return ImageFormat::Pgm,
            b'3' | b'6' => return ImageFormat::Ppm,
            b'7' => return ImageFormat::Pam,
            _ => {}
        }
    }
    ImageFormat::Unknown
}

/// 파일, 스트림, 표준 입출력과 데이터를 주고받기 위한 인메모리 바이트 래퍼입니다.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Blob {
    data: Vec<u8>,
}

impl Blob {
    /// 기존 바이트 벡터로부터 `Blob`을 생성합니다.
    pub fn new(data: Vec<u8>) -> Self {
        Self { data }
    }

    /// 파일 전체를 읽어 `Blob`으로 불러옵니다.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let data = fs::read(path)?;
        Ok(Self { data })
    }

    /// 임의의 `Read` 스트림에서 끝까지 읽어 `Blob`을 생성합니다.
    pub fn from_reader<R: Read>(mut reader: R) -> Result<Self> {
        let mut data = Vec::new();
        reader.read_to_end(&mut data)?;
        Ok(Self { data })
    }

    /// 표준 입력(`stdin`)에서 전체 바이트를 읽어 `Blob`을 생성합니다.
    pub fn from_stdin() -> Result<Self> {
        Self::from_reader(io::stdin().lock())
    }

    /// 보유한 바이트 데이터를 파일로 저장합니다.
    pub fn write_to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        fs::write(path, &self.data)?;
        Ok(())
    }

    /// 보유한 바이트 데이터를 `Write` 스트림에 쓰고 플러시합니다.
    pub fn write_to_writer<W: Write>(&self, mut writer: W) -> Result<()> {
        writer.write_all(&self.data)?;
        writer.flush()?;
        Ok(())
    }

    /// 보유한 바이트 데이터를 표준 출력(`stdout`)으로 내보냅니다.
    pub fn write_to_stdout(&self) -> Result<()> {
        self.write_to_writer(io::stdout().lock())
    }

    /// 내부 바이트 슬라이스 참조를 반환합니다.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// `Blob`을 소비하고 내부 바이트 벡터의 소유권을 반환합니다.
    #[inline]
    pub fn into_bytes(self) -> Vec<u8> {
        self.data
    }

    /// 저장된 바이트 길이를 반환합니다.
    #[inline]
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// 저장된 데이터가 비어 있는지 여부를 반환합니다.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// 저장된 데이터의 매직 바이트를 분석해 이미지 포맷을 반환합니다.
    #[inline]
    pub fn detect_format(&self) -> ImageFormat {
        detect_format(&self.data)
    }
}
