//! European Data Format (EDF, Kemp et al. 1992) binary header and data-record parser/writer.

use crate::error::{BiosignalError, Result};
use crate::signal::Signal;

/// Per-channel metadata stored in the EDF signal header table (`256 * ns` bytes).
#[derive(Debug, Clone, PartialEq)]
pub struct EdfSignalHeader {
    /// Channel label (16 ASCII bytes, e.g. `"EEG Fp1-Cz"` or `"ECG II"`).
    pub label: String,
    /// Transducer type (80 ASCII bytes).
    pub transducer: String,
    /// Physical dimension / unit (8 ASCII bytes, e.g. `"uV"`, `"mV"`).
    pub physical_dimension: String,
    /// Physical minimum value.
    pub physical_min: f64,
    /// Physical maximum value.
    pub physical_max: f64,
    /// Digital minimum value (`i16` range, typically `-32768`).
    pub digital_min: i16,
    /// Digital maximum value (`i16` range, typically `32767`).
    pub digital_max: i16,
    /// Prefiltering description (80 ASCII bytes).
    pub prefiltering: String,
    /// Number of samples stored per data record for this channel.
    pub samples_per_record: usize,
}

impl EdfSignalHeader {
    /// Converts a raw 16-bit digital integer sample into physical units.
    #[inline]
    pub fn digital_to_physical(&self, dig: i16) -> f64 {
        let dig_span = (self.digital_max as f64) - (self.digital_min as f64);
        if dig_span.abs() < f64::EPSILON {
            return self.physical_min;
        }
        let gain = (self.physical_max - self.physical_min) / dig_span;
        self.physical_min + (dig as f64 - self.digital_min as f64) * gain
    }
}

/// Top-level 256-byte EDF file header plus per-signal headers.
#[derive(Debug, Clone, PartialEq)]
pub struct EdfHeader {
    /// EDF version string (typically `"0"`).
    pub version: String,
    /// Local patient identification (80 ASCII bytes).
    pub patient_id: String,
    /// Local recording identification (80 ASCII bytes).
    pub recording_id: String,
    /// Start date (`dd.mm.yy`, 8 ASCII bytes).
    pub start_date: String,
    /// Start time (`hh.mm.ss`, 8 ASCII bytes).
    pub start_time: String,
    /// Total header size in bytes (`256 * (1 + num_signals)`).
    pub header_bytes: usize,
    /// Reserved field (44 ASCII bytes, e.g. `"EDF+C"` for EDF+).
    pub reserved: String,
    /// Number of data records (`-1` if unknown in streaming files, `>= 0` otherwise).
    pub num_data_records: i64,
    /// Duration of each data record in seconds.
    pub record_duration_secs: f64,
    /// Per-signal header definitions.
    pub signals: Vec<EdfSignalHeader>,
}

/// Decoded EDF recording containing header metadata and physical-unit channels.
#[derive(Debug, Clone, PartialEq)]
pub struct EdfFile {
    /// Parsed EDF header.
    pub header: EdfHeader,
    /// Decoded physical-unit [`Signal`] for each channel.
    pub signals: Vec<Signal>,
}

/// Metadata supplied when writing a new EDF binary buffer.
#[derive(Debug, Clone, PartialEq)]
pub struct EdfWriteMeta {
    /// Local patient identification (truncated/padded to 80 ASCII bytes).
    pub patient_id: String,
    /// Local recording identification (truncated/padded to 80 ASCII bytes).
    pub recording_id: String,
    /// Start date in `dd.mm.yy` format (8 ASCII bytes).
    pub start_date: String,
    /// Start time in `hh.mm.ss` format (8 ASCII bytes).
    pub start_time: String,
}

impl Default for EdfWriteMeta {
    fn default() -> Self {
        Self {
            patient_id: "X X X X".to_string(),
            recording_id: "Startdate X X X X".to_string(),
            start_date: "01.01.26".to_string(),
            start_time: "00.00.00".to_string(),
        }
    }
}

fn push_ascii_field(buf: &mut Vec<u8>, text: &str, width: usize) {
    let bytes = text.as_bytes();
    let take = bytes.len().min(width);
    buf.extend_from_slice(&bytes[..take]);
    for _ in take..width {
        buf.push(b' ');
    }
}

fn format_edf_f64(val: f64, width: usize) -> String {
    for prec in (0..=6).rev() {
        let s = format!("{val:.prec$}");
        if s.len() <= width {
            return s;
        }
    }
    let s = format!("{val:.1e}");
    s.chars().take(width).collect()
}

fn read_ascii_trimmed(bytes: &[u8]) -> Result<String> {
    let s = std::str::from_utf8(bytes).map_err(|_| BiosignalError::InvalidParameter {
        name: "edf",
        reason: "non-UTF8 bytes in ASCII EDF header field",
    })?;
    Ok(s.trim().to_string())
}

fn parse_header_f64(bytes: &[u8]) -> Result<f64> {
    let s = read_ascii_trimmed(bytes)?;
    let v: f64 = s.parse().map_err(|_| BiosignalError::InvalidParameter {
        name: "edf",
        reason: "failed to parse floating-point EDF header field",
    })?;
    if !v.is_finite() {
        return Err(BiosignalError::InvalidParameter {
            name: "edf",
            reason: "non-finite floating-point EDF header field",
        });
    }
    Ok(v)
}

fn parse_header_i64(bytes: &[u8]) -> Result<i64> {
    let s = read_ascii_trimmed(bytes)?;
    s.parse().map_err(|_| BiosignalError::InvalidParameter {
        name: "edf",
        reason: "failed to parse integer EDF header field",
    })
}

/// Encodes one or more [`Signal`] channels into a standard EDF binary buffer.
///
/// All channels must span an integer number of `record_duration_secs` data records
/// (each channel may have its own sampling rate so long as `sample_rate * record_duration_secs`
/// is an exact positive integer and every channel has the same number of records).
pub fn write_edf(
    meta: &EdfWriteMeta,
    signals: &[&Signal],
    record_duration_secs: f64,
) -> Result<Vec<u8>> {
    if signals.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if !record_duration_secs.is_finite() || record_duration_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "record_duration_secs",
            reason: "must be finite and > 0.0",
        });
    }

    let ns = signals.len();
    let mut spr_list = Vec::with_capacity(ns);
    let mut num_records: Option<usize> = None;
    let mut phys_ranges = Vec::with_capacity(ns);

    for sig in signals {
        if sig.is_empty() {
            return Err(BiosignalError::EmptySignal);
        }
        let spr_f = sig.sample_rate() * record_duration_secs;
        let spr = spr_f.round() as usize;
        if spr == 0 || (spr as f64 - spr_f).abs() > 1e-6 {
            return Err(BiosignalError::InvalidParameter {
                name: "record_duration_secs",
                reason: "sample_rate * record_duration_secs must be an exact positive integer",
            });
        }
        if !sig.len().is_multiple_of(spr) {
            return Err(BiosignalError::InvalidParameter {
                name: "samples",
                reason: "signal length must be an exact multiple of samples_per_record",
            });
        }
        let recs = sig.len() / spr;
        match num_records {
            None => num_records = Some(recs),
            Some(prev) if prev != recs => {
                return Err(BiosignalError::LengthMismatch {
                    expected: prev,
                    actual: recs,
                });
            }
            _ => {}
        }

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
        if (pmax - pmin).abs() < 1e-12 {
            pmin -= 1.0;
            pmax += 1.0;
        }
        spr_list.push(spr);
        phys_ranges.push((pmin, pmax));
    }

    let n_records = num_records.unwrap_or(0);
    let header_bytes = 256 * (1 + ns);
    let record_samples: usize = spr_list.iter().sum();
    let mut buf = Vec::with_capacity(header_bytes + n_records * record_samples * 2);

    // Fixed 256-byte general header
    push_ascii_field(&mut buf, "0", 8);
    push_ascii_field(&mut buf, &meta.patient_id, 80);
    push_ascii_field(&mut buf, &meta.recording_id, 80);
    push_ascii_field(&mut buf, &meta.start_date, 8);
    push_ascii_field(&mut buf, &meta.start_time, 8);
    push_ascii_field(&mut buf, &header_bytes.to_string(), 8);
    push_ascii_field(&mut buf, "", 44);
    push_ascii_field(&mut buf, &n_records.to_string(), 8);
    push_ascii_field(&mut buf, &format_edf_f64(record_duration_secs, 8), 8);
    push_ascii_field(&mut buf, &ns.to_string(), 4);

    // Per-signal headers (columnar per EDF spec)
    for (idx, sig) in signals.iter().enumerate() {
        let label = sig
            .label()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("CH{idx}"));
        push_ascii_field(&mut buf, &label, 16);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 80); // transducer
    }
    for sig in signals {
        push_ascii_field(&mut buf, sig.unit().unwrap_or("au"), 8);
    }
    for &(pmin, _) in &phys_ranges {
        push_ascii_field(&mut buf, &format_edf_f64(pmin, 8), 8);
    }
    for &(_, pmax) in &phys_ranges {
        push_ascii_field(&mut buf, &format_edf_f64(pmax, 8), 8);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "-32768", 8);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "32767", 8);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 80); // prefiltering
    }
    for &spr in &spr_list {
        push_ascii_field(&mut buf, &spr.to_string(), 8);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 32); // reserved
    }

    // Interleaved little-endian i16 data records
    for rec in 0..n_records {
        for (ch, sig) in signals.iter().enumerate() {
            let spr = spr_list[ch];
            let (pmin, pmax) = phys_ranges[ch];
            let scale = 65_535.0 / (pmax - pmin);
            let start = rec * spr;
            for &val in &sig.samples()[start..start + spr] {
                let q = (-32_768.0 + (val - pmin) * scale)
                    .round()
                    .clamp(-32_768.0, 32_767.0) as i16;
                buf.extend_from_slice(&q.to_le_bytes());
            }
        }
    }

    Ok(buf)
}

/// Parses a standard EDF binary buffer into its [`EdfHeader`] and physical-unit [`Signal`]s.
pub fn parse_edf(bytes: &[u8]) -> Result<EdfFile> {
    if bytes.len() < 256 {
        return Err(BiosignalError::InsufficientSamples {
            required: 256,
            actual: bytes.len(),
        });
    }

    let version = read_ascii_trimmed(&bytes[0..8])?;
    let patient_id = read_ascii_trimmed(&bytes[8..88])?;
    let recording_id = read_ascii_trimmed(&bytes[88..168])?;
    let start_date = read_ascii_trimmed(&bytes[168..176])?;
    let start_time = read_ascii_trimmed(&bytes[176..184])?;
    let header_bytes = parse_header_i64(&bytes[184..192])? as usize;
    let reserved = read_ascii_trimmed(&bytes[192..236])?;
    let num_data_records = parse_header_i64(&bytes[236..244])?;
    let record_duration_secs = parse_header_f64(&bytes[244..252])?;
    let ns = parse_header_i64(&bytes[252..256])? as usize;

    if ns == 0 || record_duration_secs <= 0.0 {
        return Err(BiosignalError::InvalidParameter {
            name: "edf_header",
            reason: "num_signals and record_duration_secs must be positive",
        });
    }
    let expected_header_bytes = 256 * (1 + ns);
    if header_bytes != expected_header_bytes || bytes.len() < header_bytes {
        return Err(BiosignalError::InvalidParameter {
            name: "header_bytes",
            reason: "EDF header byte length does not match 256 * (1 + num_signals)",
        });
    }

    let mut offset = 256;
    let mut read_table = |width: usize| -> Result<Vec<String>> {
        let mut items = Vec::with_capacity(ns);
        for _ in 0..ns {
            items.push(read_ascii_trimmed(&bytes[offset..offset + width])?);
            offset += width;
        }
        Ok(items)
    };

    let labels = read_table(16)?;
    let transducers = read_table(80)?;
    let dims = read_table(8)?;
    let pmins_s = read_table(8)?;
    let pmaxs_s = read_table(8)?;
    let dmins_s = read_table(8)?;
    let dmaxs_s = read_table(8)?;
    let prefilters = read_table(80)?;
    let sprs_s = read_table(8)?;
    let _reserved_sig = read_table(32)?;

    let mut sig_headers = Vec::with_capacity(ns);
    for i in 0..ns {
        let physical_min: f64 = pmins_s[i]
            .parse()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "physical_min",
                reason: "invalid float in EDF signal header",
            })?;
        let physical_max: f64 = pmaxs_s[i]
            .parse()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "physical_max",
                reason: "invalid float in EDF signal header",
            })?;
        let digital_min: i16 = dmins_s[i]
            .parse()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "digital_min",
                reason: "invalid i16 in EDF signal header",
            })?;
        let digital_max: i16 = dmaxs_s[i]
            .parse()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "digital_max",
                reason: "invalid i16 in EDF signal header",
            })?;
        let samples_per_record: usize = sprs_s[i]
            .parse()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "samples_per_record",
                reason: "invalid integer in EDF signal header",
            })?;

        sig_headers.push(EdfSignalHeader {
            label: labels[i].clone(),
            transducer: transducers[i].clone(),
            physical_dimension: dims[i].clone(),
            physical_min,
            physical_max,
            digital_min,
            digital_max,
            prefiltering: prefilters[i].clone(),
            samples_per_record,
        });
    }

    let bytes_per_record: usize = sig_headers.iter().map(|s| s.samples_per_record * 2).sum();
    let payload = &bytes[header_bytes..];
    let actual_records = if num_data_records < 0 {
        if bytes_per_record == 0 {
            0
        } else {
            payload.len() / bytes_per_record
        }
    } else {
        num_data_records as usize
    };

    if payload.len() < actual_records * bytes_per_record {
        return Err(BiosignalError::InsufficientSamples {
            required: header_bytes + actual_records * bytes_per_record,
            actual: bytes.len(),
        });
    }

    let mut channel_samples: Vec<Vec<f64>> = sig_headers
        .iter()
        .map(|s| Vec::with_capacity(actual_records * s.samples_per_record))
        .collect();

    let mut pos = 0usize;
    for _ in 0..actual_records {
        for (ch, hdr) in sig_headers.iter().enumerate() {
            for _ in 0..hdr.samples_per_record {
                let raw = i16::from_le_bytes([payload[pos], payload[pos + 1]]);
                pos += 2;
                channel_samples[ch].push(hdr.digital_to_physical(raw));
            }
        }
    }

    let mut signals = Vec::with_capacity(ns);
    for (hdr, samples) in sig_headers.iter().zip(channel_samples.into_iter()) {
        let fs = hdr.samples_per_record as f64 / record_duration_secs;
        let mut sig = Signal::new(samples, fs)?;
        if !hdr.label.is_empty() {
            sig = sig.with_label(hdr.label.clone());
        }
        if !hdr.physical_dimension.is_empty() {
            sig = sig.with_unit(hdr.physical_dimension.clone());
        }
        signals.push(sig);
    }

    Ok(EdfFile {
        header: EdfHeader {
            version,
            patient_id,
            recording_id,
            start_date,
            start_time,
            header_bytes,
            reserved,
            num_data_records,
            record_duration_secs,
            signals: sig_headers,
        },
        signals,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn roundtrips_multirate_channels_through_edf_binary() {
        let ecg = sine_wave(1.2, 1.5, 0.0, 2.0, 250.0)
            .unwrap()
            .with_label("ECG II")
            .with_unit("mV");
        let resp = sine_wave(0.25, 2.0, 0.0, 2.0, 50.0)
            .unwrap()
            .with_label("RESP")
            .with_unit("au");

        let meta = EdfWriteMeta {
            patient_id: "SUBJ001 M 01-JAN-1990 Demo".to_string(),
            recording_id: "Startdate 31-DEC-2026 Lab01".to_string(),
            start_date: "31.12.26".to_string(),
            start_time: "23.59.00".to_string(),
        };

        let bytes = write_edf(&meta, &[&ecg, &resp], 1.0).unwrap();
        // Header = 256 * 3 = 768 bytes; data = 2 records * (250 + 50) * 2 = 1200 bytes
        assert_eq!(bytes.len(), 768 + 1200);

        let parsed = parse_edf(&bytes).unwrap();
        assert_eq!(parsed.header.version, "0");
        assert_eq!(parsed.header.patient_id, meta.patient_id);
        assert_eq!(parsed.header.num_data_records, 2);
        assert_eq!(parsed.signals.len(), 2);
        assert_eq!(parsed.signals[0].label(), Some("ECG II"));
        assert_eq!(parsed.signals[0].unit(), Some("mV"));
        assert!((parsed.signals[0].sample_rate() - 250.0).abs() < 1e-9);
        assert!((parsed.signals[1].sample_rate() - 50.0).abs() < 1e-9);

        // 16-bit quantization accuracy should be within ~1e-3 of full scale
        for (a, b) in ecg.samples().iter().zip(parsed.signals[0].samples().iter()) {
            assert!((a - b).abs() < 1e-3, "orig={a}, parsed={b}");
        }
    }

    #[test]
    fn rejects_truncated_edf_buffer() {
        assert!(parse_edf(&[b' '; 100]).is_err());
    }
}
