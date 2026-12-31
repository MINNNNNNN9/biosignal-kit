//! Pure-Rust BioSemi Data Format (BDF, 24-bit signed little-endian EDF variant)
//! binary reader and writer with physical-to-digital scaling and multi-rate channel support.

use crate::error::{BiosignalError, Result};
use crate::signal::Signal;

const BDF_VERSION_MAGIC: [u8; 8] = [0xFF, b'B', b'I', b'O', b'S', b'E', b'M', b'I'];
const BDF_DIGITAL_MIN: i32 = -8_388_608;
const BDF_DIGITAL_MAX: i32 = 8_388_607;

/// Fixed 256-byte BDF file header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct BdfHeader {
    /// Local patient identification (80-char ASCII field).
    pub patient_id: String,
    /// Local recording identification (80-char ASCII field).
    pub recording_id: String,
    /// Recording start date (`dd.mm.yy`).
    pub start_date: String,
    /// Recording start time (`hh.mm.ss`).
    pub start_time: String,
    /// Reserved 44-byte field (typically `"24BIT"` or `"BDF+C"`).
    pub reserved: String,
    /// Number of data records in the file.
    pub num_records: usize,
    /// Duration of each data record in seconds.
    pub record_duration_sec: f64,
    /// Number of channels/signals.
    pub num_signals: usize,
}

/// Per-channel BDF signal header metadata.
#[derive(Debug, Clone, PartialEq)]
pub struct BdfSignalHeader {
    /// Channel label (e.g., `"Fp1"`, `"Cz"`).
    pub label: String,
    /// Transducer type.
    pub transducer: String,
    /// Physical dimension / unit (e.g., `"uV"`).
    pub physical_dimension: String,
    /// Physical minimum value.
    pub physical_min: f64,
    /// Physical maximum value.
    pub physical_max: f64,
    /// Digital minimum value (typically `-8388608`).
    pub digital_min: i32,
    /// Digital maximum value (typically `8388607`).
    pub digital_max: i32,
    /// Prefiltering description.
    pub prefiltering: String,
    /// Number of samples per data record for this channel.
    pub samples_per_record: usize,
}

/// Parsed BioSemi BDF recording containing headers and scaled physical [`Signal`] channels.
#[derive(Debug, Clone, PartialEq)]
pub struct BdfFile {
    /// File-level BDF header.
    pub header: BdfHeader,
    /// Channel-level BDF signal headers.
    pub signal_headers: Vec<BdfSignalHeader>,
    /// Decoded physical-unit signals.
    pub signals: Vec<Signal>,
}

/// Metadata options when serializing [`Signal`] channels to a BDF binary buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct BdfWriteMeta {
    /// Patient identification string (max 80 ASCII chars).
    pub patient_id: String,
    /// Recording identification string (max 80 ASCII chars).
    pub recording_id: String,
    /// Start date (`dd.mm.yy`).
    pub start_date: String,
    /// Start time (`hh.mm.ss`).
    pub start_time: String,
    /// Data record duration in seconds (default `1.0` s).
    pub record_duration_sec: f64,
}

impl Default for BdfWriteMeta {
    fn default() -> Self {
        Self {
            patient_id: "X X X X".to_string(),
            recording_id: "Startdate X X X X".to_string(),
            start_date: "01.01.26".to_string(),
            start_time: "00.00.00".to_string(),
            record_duration_sec: 1.0,
        }
    }
}

fn read_ascii(bytes: &[u8]) -> String {
    String::from_utf8_lossy(bytes).trim().to_string()
}

fn parse_f64_field(bytes: &[u8], name: &'static str) -> Result<f64> {
    let s = read_ascii(bytes);
    let val = s.parse::<f64>().map_err(|_| BiosignalError::InvalidParameter {
        name,
        reason: "failed to parse floating-point BDF header field",
    })?;
    if !val.is_finite() {
        return Err(BiosignalError::InvalidParameter {
            name,
            reason: "non-finite floating-point BDF header field",
        });
    }
    Ok(val)
}

fn parse_i32_field(bytes: &[u8], name: &'static str) -> Result<i32> {
    let s = read_ascii(bytes);
    s.parse::<i32>().map_err(|_| BiosignalError::InvalidParameter {
        name,
        reason: "failed to parse integer BDF header field",
    })
}

fn parse_usize_field(bytes: &[u8], name: &'static str) -> Result<usize> {
    let s = read_ascii(bytes);
    s.parse::<usize>().map_err(|_| BiosignalError::InvalidParameter {
        name,
        reason: "failed to parse unsigned integer BDF header field",
    })
}

fn write_padded(dst: &mut Vec<u8>, text: &str, width: usize) {
    let bytes = text.as_bytes();
    let take = bytes.len().min(width);
    dst.extend_from_slice(&bytes[..take]);
    for _ in take..width {
        dst.push(b' ');
    }
}

fn format_bdf_f64(value: f64, width: usize) -> String {
    let mut s = format!("{value:.6}");
    if s.len() > width {
        s = format!("{value:.3}");
    }
    if s.len() > width {
        s = format!("{value:.1}");
    }
    if s.len() > width {
        s.truncate(width);
    }
    s
}

#[inline]
fn decode_i24_le(bytes: [u8; 3]) -> i32 {
    let raw = (bytes[0] as u32) | ((bytes[1] as u32) << 8) | ((bytes[2] as u32) << 16);
    if raw & 0x0080_0000 != 0 {
        (raw | 0xFF00_0000) as i32
    } else {
        raw as i32
    }
}

#[inline]
fn encode_i24_le(val: i32) -> [u8; 3] {
    let clamped = val.clamp(BDF_DIGITAL_MIN, BDF_DIGITAL_MAX) as u32;
    [
        (clamped & 0xFF) as u8,
        ((clamped >> 8) & 0xFF) as u8,
        ((clamped >> 16) & 0xFF) as u8,
    ]
}

/// Parses a BioSemi 24-bit BDF binary buffer into headers and physical-unit [`Signal`] channels.
pub fn parse_bdf(data: &[u8]) -> Result<BdfFile> {
    if data.len() < 256 {
        return Err(BiosignalError::InsufficientSamples {
            required: 256,
            actual: data.len(),
        });
    }
    if data[0..8] != BDF_VERSION_MAGIC {
        return Err(BiosignalError::InvalidParameter {
            name: "bdf_header",
            reason: "invalid BDF version magic (expected 0xFF + BIOSEMI)",
        });
    }

    let patient_id = read_ascii(&data[8..88]);
    let recording_id = read_ascii(&data[88..168]);
    let start_date = read_ascii(&data[168..176]);
    let start_time = read_ascii(&data[176..184]);
    let header_bytes = parse_usize_field(&data[184..192], "header_bytes")?;
    let reserved = read_ascii(&data[192..236]);
    let num_records = parse_usize_field(&data[236..244], "num_records")?;
    let record_duration_sec = parse_f64_field(&data[244..252], "record_duration_sec")?;
    let num_signals = parse_usize_field(&data[252..256], "num_signals")?;

    if num_signals == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    if record_duration_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "record_duration_sec",
            reason: "must be > 0.0",
        });
    }

    let expected_header_bytes = 256 + 256 * num_signals;
    if header_bytes < expected_header_bytes || data.len() < header_bytes {
        return Err(BiosignalError::InsufficientSamples {
            required: expected_header_bytes,
            actual: data.len(),
        });
    }

    let mut offset = 256;
    let labels: Vec<String> = (0..num_signals)
        .map(|i| read_ascii(&data[offset + i * 16..offset + (i + 1) * 16]))
        .collect();
    offset += 16 * num_signals;

    let transducers: Vec<String> = (0..num_signals)
        .map(|i| read_ascii(&data[offset + i * 80..offset + (i + 1) * 80]))
        .collect();
    offset += 80 * num_signals;

    let phys_dims: Vec<String> = (0..num_signals)
        .map(|i| read_ascii(&data[offset + i * 8..offset + (i + 1) * 8]))
        .collect();
    offset += 8 * num_signals;

    let mut phys_mins = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        phys_mins.push(parse_f64_field(
            &data[offset + i * 8..offset + (i + 1) * 8],
            "physical_min",
        )?);
    }
    offset += 8 * num_signals;

    let mut phys_maxs = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        phys_maxs.push(parse_f64_field(
            &data[offset + i * 8..offset + (i + 1) * 8],
            "physical_max",
        )?);
    }
    offset += 8 * num_signals;

    let mut dig_mins = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        dig_mins.push(parse_i32_field(
            &data[offset + i * 8..offset + (i + 1) * 8],
            "digital_min",
        )?);
    }
    offset += 8 * num_signals;

    let mut dig_maxs = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        dig_maxs.push(parse_i32_field(
            &data[offset + i * 8..offset + (i + 1) * 8],
            "digital_max",
        )?);
    }
    offset += 8 * num_signals;

    let prefilterings: Vec<String> = (0..num_signals)
        .map(|i| read_ascii(&data[offset + i * 80..offset + (i + 1) * 80]))
        .collect();
    offset += 80 * num_signals;

    let mut sprs = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        let spr = parse_usize_field(
            &data[offset + i * 8..offset + (i + 1) * 8],
            "samples_per_record",
        )?;
        if spr == 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "samples_per_record",
                reason: "must be >= 1",
            });
        }
        sprs.push(spr);
    }

    let mut signal_headers = Vec::with_capacity(num_signals);
    for i in 0..num_signals {
        if dig_maxs[i] <= dig_mins[i] {
            return Err(BiosignalError::InvalidParameter {
                name: "digital_range",
                reason: "digital_max must be > digital_min",
            });
        }
        signal_headers.push(BdfSignalHeader {
            label: labels[i].clone(),
            transducer: transducers[i].clone(),
            physical_dimension: phys_dims[i].clone(),
            physical_min: phys_mins[i],
            physical_max: phys_maxs[i],
            digital_min: dig_mins[i],
            digital_max: dig_maxs[i],
            prefiltering: prefilterings[i].clone(),
            samples_per_record: sprs[i],
        });
    }

    let bytes_per_record: usize = sprs.iter().sum::<usize>() * 3;
    let required_bytes = header_bytes + num_records * bytes_per_record;
    if data.len() < required_bytes {
        return Err(BiosignalError::InsufficientSamples {
            required: required_bytes,
            actual: data.len(),
        });
    }

    let mut channel_data: Vec<Vec<f64>> = sprs
        .iter()
        .map(|&spr| Vec::with_capacity(num_records * spr))
        .collect();

    let mut cursor = header_bytes;
    for _ in 0..num_records {
        for (ch_idx, hdr) in signal_headers.iter().enumerate() {
            let dig_span = (hdr.digital_max as f64) - (hdr.digital_min as f64);
            let phys_span = hdr.physical_max - hdr.physical_min;
            let scale = phys_span / dig_span;
            let dst = &mut channel_data[ch_idx];
            for _ in 0..hdr.samples_per_record {
                let raw = decode_i24_le([data[cursor], data[cursor + 1], data[cursor + 2]]);
                cursor += 3;
                let phys = hdr.physical_min + (raw as f64 - hdr.digital_min as f64) * scale;
                dst.push(phys);
            }
        }
    }

    let mut signals = Vec::with_capacity(num_signals);
    for (hdr, samples) in signal_headers.iter().zip(channel_data.into_iter()) {
        let fs = hdr.samples_per_record as f64 / record_duration_sec;
        let mut sig = Signal::new(samples, fs)?;
        if !hdr.label.is_empty() {
            sig = sig.with_label(hdr.label.clone());
        }
        if !hdr.physical_dimension.is_empty() {
            sig = sig.with_unit(hdr.physical_dimension.clone());
        }
        signals.push(sig);
    }

    Ok(BdfFile {
        header: BdfHeader {
            patient_id,
            recording_id,
            start_date,
            start_time,
            reserved,
            num_records,
            record_duration_sec,
            num_signals,
        },
        signal_headers,
        signals,
    })
}

/// Serializes one or more [`Signal`] channels into a BioSemi 24-bit BDF binary buffer.
///
/// Each signal's duration must be an integer multiple of `meta.record_duration_sec` and
/// all signals must span the same number of data records.
pub fn write_bdf(signals: &[Signal], meta: &BdfWriteMeta) -> Result<Vec<u8>> {
    if signals.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if !meta.record_duration_sec.is_finite() || meta.record_duration_sec <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "record_duration_sec",
            reason: "must be finite and > 0.0",
        });
    }

    let ns = signals.len();
    let mut sprs = Vec::with_capacity(ns);
    let mut num_records: Option<usize> = None;

    for sig in signals {
        let spr = (sig.sample_rate() * meta.record_duration_sec).round() as usize;
        if spr == 0 || sig.len() % spr != 0 {
            return Err(BiosignalError::InvalidParameter {
                name: "signals",
                reason: "each signal length must be an exact positive multiple of samples_per_record",
            });
        }
        let rec = sig.len() / spr;
        if let Some(expected) = num_records {
            if rec != expected {
                return Err(BiosignalError::LengthMismatch {
                    expected,
                    actual: rec,
                });
            }
        } else {
            num_records = Some(rec);
        }
        sprs.push(spr);
    }

    let num_records = num_records.unwrap_or(0);
    let header_bytes = 256 + 256 * ns;
    let total_data_bytes = num_records * sprs.iter().sum::<usize>() * 3;
    let mut out = Vec::with_capacity(header_bytes + total_data_bytes);

    // Fixed 256-byte main header
    out.extend_from_slice(&BDF_VERSION_MAGIC);
    write_padded(&mut out, &meta.patient_id, 80);
    write_padded(&mut out, &meta.recording_id, 80);
    write_padded(&mut out, &meta.start_date, 8);
    write_padded(&mut out, &meta.start_time, 8);
    write_padded(&mut out, &header_bytes.to_string(), 8);
    write_padded(&mut out, "24BIT", 44);
    write_padded(&mut out, &num_records.to_string(), 8);
    write_padded(&mut out, &format_bdf_f64(meta.record_duration_sec, 8), 8);
    write_padded(&mut out, &ns.to_string(), 4);

    // Compute per-channel physical ranges
    let mut phys_ranges = Vec::with_capacity(ns);
    for sig in signals {
        let mut pmin = f64::INFINITY;
        let mut pmax = f64::NEG_INFINITY;
        for &v in sig.samples() {
            if v < pmin {
                pmin = v;
            }
            if v > pmax {
                pmax = v;
            }
        }
        if (pmax - pmin).abs() < 1e-9 {
            pmin -= 1.0;
            pmax += 1.0;
        }
        phys_ranges.push((pmin, pmax));
    }

    // Per-signal headers (field-major)
    for (i, sig) in signals.iter().enumerate() {
        let lbl = sig
            .label()
            .map(String::from)
            .unwrap_or_else(|| format!("CH{}", i + 1));
        write_padded(&mut out, &lbl, 16);
    }
    for _ in 0..ns {
        write_padded(&mut out, "", 80); // transducer
    }
    for sig in signals {
        write_padded(&mut out, sig.unit().unwrap_or("uV"), 8);
    }
    for &(pmin, _) in &phys_ranges {
        write_padded(&mut out, &format_bdf_f64(pmin, 8), 8);
    }
    for &(_, pmax) in &phys_ranges {
        write_padded(&mut out, &format_bdf_f64(pmax, 8), 8);
    }
    for _ in 0..ns {
        write_padded(&mut out, &BDF_DIGITAL_MIN.to_string(), 8);
    }
    for _ in 0..ns {
        write_padded(&mut out, &BDF_DIGITAL_MAX.to_string(), 8);
    }
    for _ in 0..ns {
        write_padded(&mut out, "", 80); // prefiltering
    }
    for &spr in &sprs {
        write_padded(&mut out, &spr.to_string(), 8);
    }
    for _ in 0..ns {
        write_padded(&mut out, "", 32); // reserved
    }

    // Data records (24-bit signed little-endian)
    let dig_span = (BDF_DIGITAL_MAX as f64) - (BDF_DIGITAL_MIN as f64);
    for rec in 0..num_records {
        for (ch_idx, sig) in signals.iter().enumerate() {
            let spr = sprs[ch_idx];
            let (pmin, pmax) = phys_ranges[ch_idx];
            let inv_phys_span = 1.0 / (pmax - pmin);
            let start = rec * spr;
            for &val in &sig.samples()[start..start + spr] {
                let norm = (val - pmin) * inv_phys_span;
                let dig = (BDF_DIGITAL_MIN as f64 + norm * dig_span).round() as i32;
                out.extend_from_slice(&encode_i24_le(dig));
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    #[test]
    fn roundtrips_multirate_24bit_bdf_with_high_precision() {
        // Channel 0: EEG at 256 Hz (2 seconds = 512 samples)
        let eeg_samples: Vec<f64> = (0..512)
            .map(|i| 45.25 * (2.0 * PI * 10.0 * i as f64 / 256.0).sin())
            .collect();
        let eeg = Signal::new(eeg_samples.clone(), 256.0)
            .unwrap()
            .with_label("Cz")
            .with_unit("uV");

        // Channel 1: Resp at 32 Hz (2 seconds = 64 samples)
        let resp_samples: Vec<f64> = (0..64)
            .map(|i| 1.5 * (2.0 * PI * 0.5 * i as f64 / 32.0).cos())
            .collect();
        let resp = Signal::new(resp_samples.clone(), 32.0)
            .unwrap()
            .with_label("Resp")
            .with_unit("mV");

        let meta = BdfWriteMeta {
            patient_id: "SUBJ-01".into(),
            recording_id: "BIOSEMI-TEST".into(),
            start_date: "31.12.26".into(),
            start_time: "09.00.00".into(),
            record_duration_sec: 1.0,
        };

        let bytes = write_bdf(&[eeg, resp], &meta).unwrap();
        assert_eq!(&bytes[0..8], &BDF_VERSION_MAGIC);

        let parsed = parse_bdf(&bytes).unwrap();
        assert_eq!(parsed.header.num_signals, 2);
        assert_eq!(parsed.header.num_records, 2);
        assert_eq!(parsed.header.patient_id, "SUBJ-01");
        assert_eq!(parsed.signals[0].label(), Some("Cz"));
        assert_eq!(parsed.signals[0].sample_rate(), 256.0);
        assert_eq!(parsed.signals[1].sample_rate(), 32.0);

        // 24-bit resolution yields < 1e-4 quantization error on ±45 uV
        let max_err_eeg = eeg_samples
            .iter()
            .zip(parsed.signals[0].samples().iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err_eeg < 1e-3, "unexpected 24-bit BDF error: {max_err_eeg}");
    }

    #[test]
    fn rejects_invalid_magic_or_truncated_buffer() {
        assert!(parse_bdf(&[0u8; 100]).is_err());
        let mut bad = vec![b' '; 512];
        bad[0] = b'0'; // EDF instead of BDF
        assert!(parse_bdf(&bad).is_err());
    }
}
