//! 各平台 mock 响应复用的确定性媒体资产。

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use std::sync::OnceLock;

/// 可解码的一像素 PNG。
pub const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x00\x01\x00\x00\x00\x01\x08\x06\x00\x00\x00\x1f\x15\xc4\x89\x00\x00\x00\rIDAT\x08\xd7c\xf8\xcf\xc0\xf0\x1f\x00\x05\x00\x01\xff\x89\x99=\x1d\x00\x00\x00\x00IEND\xaeB`\x82";

/// 可播放的 H.264 MP4 测试片段。
pub const MP4: &[u8] = include_bytes!("../assets/mock-video.mp4");

static WAV: OnceLock<Vec<u8>> = OnceLock::new();

/// 返回 440Hz、16-bit、24kHz 单声道 WAV。
pub fn wav() -> &'static [u8] {
    WAV.get_or_init(generate_wav).as_slice()
}

pub fn png_base64() -> String {
    STANDARD.encode(PNG)
}

pub fn mp4_base64() -> String {
    STANDARD.encode(MP4)
}

pub fn wav_base64() -> String {
    STANDARD.encode(wav())
}

fn generate_wav() -> Vec<u8> {
    const SAMPLE_RATE: u32 = 24_000;
    const SAMPLE_COUNT: u32 = SAMPLE_RATE * 2;
    const CHANNELS: u16 = 1;
    const BITS_PER_SAMPLE: u16 = 16;
    let data_size = SAMPLE_COUNT * u32::from(CHANNELS) * u32::from(BITS_PER_SAMPLE / 8);
    let mut bytes = Vec::with_capacity(44 + data_size as usize);
    bytes.extend_from_slice(b"RIFF");
    bytes.extend_from_slice(&(36 + data_size).to_le_bytes());
    bytes.extend_from_slice(b"WAVEfmt ");
    bytes.extend_from_slice(&16_u32.to_le_bytes());
    bytes.extend_from_slice(&1_u16.to_le_bytes());
    bytes.extend_from_slice(&CHANNELS.to_le_bytes());
    bytes.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    let byte_rate = SAMPLE_RATE * u32::from(CHANNELS) * u32::from(BITS_PER_SAMPLE / 8);
    bytes.extend_from_slice(&byte_rate.to_le_bytes());
    let block_align = CHANNELS * (BITS_PER_SAMPLE / 8);
    bytes.extend_from_slice(&block_align.to_le_bytes());
    bytes.extend_from_slice(&BITS_PER_SAMPLE.to_le_bytes());
    bytes.extend_from_slice(b"data");
    bytes.extend_from_slice(&data_size.to_le_bytes());

    for index in 0..SAMPLE_COUNT {
        let time = index as f32 / SAMPLE_RATE as f32;
        let sample =
            (f32::sin(2.0 * std::f32::consts::PI * 440.0 * time) * i16::MAX as f32 * 0.2) as i16;
        bytes.extend_from_slice(&sample.to_le_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn 媒体资产具有正确文件头和长度() {
        assert_eq!(&PNG[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&MP4[4..8], b"ftyp");
        assert_eq!(&wav()[..4], b"RIFF");
        assert_eq!(&wav()[8..12], b"WAVE");
        assert!(wav().len() > 90_000);
    }

    #[test]
    fn 三种资产均可编码为_base64() {
        assert!(!png_base64().is_empty());
        assert!(!mp4_base64().is_empty());
        assert!(!wav_base64().is_empty());
    }
}
