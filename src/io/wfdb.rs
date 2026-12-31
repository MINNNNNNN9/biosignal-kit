//! PhysioNet WFDB (`.hea` header and `.dat` signal) reader and writer supporting
//! Format 16 (16-bit little-endian signed) and Format 212 (12-bit packed pairs).

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// Supported WFDB binary signal storage formats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WfdbFormat {
    /// Interleaved 16-bit two's-complement little-endian signed integers (WFDB format `16`).
    Format16,
    /// Interleaved 12-bit two's-complement signed integers packed 2 samples per 3 bytes (WFDB format `212`).
    Format212,
}

impl WfdbFormat {
    /// Returns the numeric WFDB format code (`16` or `212`).
    pub fn code(self) -> u16 {
        match self {
            Self::Format16 => 16,
            Self::Format212 => 212,
        }
    }

    fn from_code(code: &str) -> Result<Self> {
        // Strip optional samples-per-frame (`xN`) or skew (`:N`) or byte-offset (`+N`) suffixes.
        let base = code
            .split(['x', ':', '+'])
            .next()
            .unwrap_or("")
            .trim();
        match base {
            "16" => Ok(Self::Format16),
            "212" => Ok(Self::Format212),
            _ => Err(BiosignalError::InvalidParameter {
                name: "format",
                reason: "unsupported WFDB format (supported: 16, 212)",
            }),
        }
    }
}

/// Per-channel metadata from a WFDB `.hea` signal specification line.
#[derive(Debug, Clone, PartialEq)]
pub struct WfdbSignalSpec {
    /// Signal data filename (e.g., `"100.dat"`).
    pub file_name: String,
    /// Binary storage format (`Format16` or `Format212`).
    pub format: WfdbFormat,
    /// ADC gain in ADC units per physical unit (WFDB default: `200.0`).
    pub adc_gain: f64,
    /// ADC value corresponding to 0 physical units (defaults to `adc_zero` if not explicitly set).
    pub baseline: i32,
    /// Physical units label (e.g., `"mV"`).
    pub units: String,
    /// ADC resolution in bits (e.g., `12` or `16`).
    pub adc_resolution_bits: u8,
    /// ADC midpoint/zero value.
    pub adc_zero: i32,
    /// Initial raw ADC sample value.
    pub initial_value: i32,
    /// 16-bit wrapping checksum of raw ADC samples.
    pub checksum: i16,
    /// Storage block size in bytes (usually `0`).
    pub block_size: usize,
    /// Channel description / lead name (e.g., `"MLII"`, `"V5"`).
    pub description: String,
}

/// Parsed WFDB `.hea` header record.
#[derive(Debug, Clone, PartialEq)]
pub struct WfdbHeader {
    /// Record identifier (first token of the header).
    pub record_name: String,
    /// Number of channels declared in the record.
    pub num_signals: usize,
    /// Sampling frequency in Hz.
    pub sample_rate: f64,
    /// Number of samples per channel.
    pub num_samples: usize,
    /// Signal specifications for each channel.
    pub signals: Vec<WfdbSignalSpec>,
    /// Comment lines (without leading `#`).
    pub comments: Vec<String>,
}

/// Decoded WFDB record containing header metadata and physical-unit channel waveforms.
#[derive(Debug, Clone, PartialEq)]
pub struct WfdbRecord {
    /// Parsed header metadata.
    pub header: WfdbHeader,
    /// Physical-unit samples indexed as `channels[channel_idx][sample_idx]`.
    pub channels: Vec<Vec<f64>>,
}

fn parse_gain_field(field: &str) -> Result<(f64, Option<i32>, String)> {
    // Format: `<gain>[(<baseline>)][/<units>]`
    let (gain_and_base, units) = match field.split_once('/') {
        Some((gb, u)) => (gb, u.to_string()),
        None => (field, "mV".to_string()),
    };

    let (gain_str, baseline) = if let Some(open) = gain_and_base.find('(') {
        let close = gain_and_base.find(')').ok_or(BiosignalError::InvalidParameter {
            name: "gain",
            reason: "unclosed '(' in WFDB gain/baseline field",
        })?;
        let base_val = gain_and_base[open + 1..close]
            .parse::<i32>()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "baseline",
                reason: "invalid integer baseline in WFDB header",
            })?;
        (&gain_and_base[..open], Some(base_val))
    } else {
        (gain_and_base, None)
    };

    let parsed_gain = gain_str
        .parse::<f64>()
        .map_err(|_| BiosignalError::InvalidParameter {
            name: "adc_gain",
            reason: "invalid float gain in WFDB header",
        })?;
    let gain = if parsed_gain == 0.0 {
        200.0
    } else if parsed_gain.is_finite() {
        parsed_gain
    } else {
        return Err(BiosignalError::InvalidParameter {
            name: "adc_gain",
            reason: "WFDB gain must be finite",
        });
    };

    Ok((gain, baseline, units))
}

/// Parses a PhysioNet WFDB `.hea` text header into a [`WfdbHeader`].
pub fn parse_wfdb_header(text: &str) -> Result<WfdbHeader> {
    let mut data_lines: Vec<&str> = Vec::new();
    let mut comments: Vec<String> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix('#') {
            comments.push(rest.trim().to_string());
        } else {
            data_lines.push(line);
        }
    }

    if data_lines.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }

    let rec_tokens: Vec<&str> = data_lines[0].split_whitespace().collect();
    if rec_tokens.len() < 2 {
        return Err(BiosignalError::InvalidParameter {
            name: "record_line",
            reason: "WFDB record line must contain at least record name and signal count",
        });
    }

    let record_name = rec_tokens[0]
        .split('/')
        .next()
        .unwrap_or(rec_tokens[0])
        .to_string();
    let num_signals = rec_tokens[1]
        .parse::<usize>()
        .map_err(|_| BiosignalError::InvalidParameter {
            name: "num_signals",
            reason: "invalid signal count in WFDB record line",
        })?;

    let sample_rate = if rec_tokens.len() >= 3 {
        let rate_str = rec_tokens[2].split('/').next().unwrap_or(rec_tokens[2]);
        rate_str
            .parse::<f64>()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "sample_rate",
                reason: "invalid sampling frequency in WFDB record line",
            })?
    } else {
        250.0
    };
    validate_sample_rate(sample_rate)?;

    let num_samples = if rec_tokens.len() >= 4 {
        rec_tokens[3]
            .parse::<usize>()
            .map_err(|_| BiosignalError::InvalidParameter {
                name: "num_samples",
                reason: "invalid sample count in WFDB record line",
            })?
    } else {
        0
    };

    if data_lines.len() < 1 + num_signals {
        return Err(BiosignalError::InvalidParameter {
            name: "signals",
            reason: "WFDB header has fewer signal specification lines than declared num_signals",
        });
    }

    let mut signals = Vec::with_capacity(num_signals);
    for line in &data_lines[1..=num_signals] {
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.len() < 2 {
            return Err(BiosignalError::InvalidParameter {
                name: "signal_line",
                reason: "WFDB signal line must include file name and format",
            });
        }
        let file_name = tokens[0].to_string();
        let format = WfdbFormat::from_code(tokens[1])?;

        let (adc_gain, explicit_baseline, units) = if tokens.len() >= 3 {
            parse_gain_field(tokens[2])?
        } else {
            (200.0, None, "mV".to_string())
        };

        let adc_resolution_bits = if tokens.len() >= 4 {
            tokens[3]
                .parse::<u8>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "adc_resolution_bits",
                    reason: "invalid ADC resolution in WFDB signal line",
                })?
        } else {
            12
        };

        let adc_zero = if tokens.len() >= 5 {
            tokens[4]
                .parse::<i32>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "adc_zero",
                    reason: "invalid ADC zero in WFDB signal line",
                })?
        } else {
            0
        };

        let initial_value = if tokens.len() >= 6 {
            tokens[5]
                .parse::<i32>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "initial_value",
                    reason: "invalid initial value in WFDB signal line",
                })?
        } else {
            adc_zero
        };

        let checksum = if tokens.len() >= 7 {
            tokens[6]
                .parse::<i16>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "checksum",
                    reason: "invalid checksum in WFDB signal line",
                })?
        } else {
            0
        };

        let block_size = if tokens.len() >= 8 {
            tokens[7]
                .parse::<usize>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "block_size",
                    reason: "invalid block size in WFDB signal line",
                })?
        } else {
            0
        };

        let description = if tokens.len() >= 9 {
            tokens[8..].join(" ")
        } else {
            String::new()
        };

        let baseline = explicit_baseline.unwrap_or(adc_zero);

        signals.push(WfdbSignalSpec {
            file_name,
            format,
            adc_gain,
            baseline,
            units,
            adc_resolution_bits,
            adc_zero,
            initial_value,
            checksum,
            block_size,
            description,
        });
    }

    Ok(WfdbHeader {
        record_name,
        num_signals,
        sample_rate,
        num_samples,
        signals,
        comments,
    })
}

/// Serializes a [`WfdbHeader`] to a PhysioNet `.hea` text string.
pub fn write_wfdb_header(header: &WfdbHeader) -> Result<String> {
    validate_sample_rate(header.sample_rate)?;
    if header.record_name.trim().is_empty() {
        return Err(BiosignalError::InvalidParameter {
            name: "record_name",
            reason: "record_name must not be empty",
        });
    }
    if header.signals.len() != header.num_signals || header.num_signals == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "num_signals",
            reason: "num_signals must be > 0 and match signals.len()",
        });
    }

    let mut out = format!(
        "{} {} {} {}\n",
        header.record_name, header.num_signals, header.sample_rate, header.num_samples
    );

    for sig in &header.signals {
        let gain_str = if sig.baseline != sig.adc_zero {
            format!("{}({})/{}", sig.adc_gain, sig.baseline, sig.units)
        } else {
            format!("{}/{}", sig.adc_gain, sig.units)
        };
        if sig.description.is_empty() {
            out.push_str(&format!(
                "{} {} {} {} {} {} {} {}\n",
                sig.file_name,
                sig.format.code(),
                gain_str,
                sig.adc_resolution_bits,
                sig.adc_zero,
                sig.initial_value,
                sig.checksum,
                sig.block_size
            ));
        } else {
            out.push_str(&format!(
                "{} {} {} {} {} {} {} {} {}\n",
                sig.file_name,
                sig.format.code(),
                gain_str,
                sig.adc_resolution_bits,
                sig.adc_zero,
                sig.initial_value,
                sig.checksum,
                sig.block_size,
                sig.description
            ));
        }
    }

    for c in &header.comments {
        out.push_str(&format!("# {c}\n"));
    }

    Ok(out)
}

fn sign_extend_12bit(raw: u16) -> i16 {
    if raw & 0x0800 != 0 {
        (raw | 0xF000) as i16
    } else {
        raw as i16
    }
}

/// Decodes interleaved WFDB `.dat` bytes into physical-unit channel waveforms according to `header`.
pub fn parse_wfdb_signals(header: &WfdbHeader, data: &[u8]) -> Result<WfdbRecord> {
    if header.signals.is_empty() || header.num_signals != header.signals.len() {
        return Err(BiosignalError::InvalidParameter {
            name: "signals",
            reason: "header must contain at least one signal specification",
        });
    }

    let format = header.signals[0].format;
    if header.signals.iter().any(|s| s.format != format) {
        return Err(BiosignalError::InvalidParameter {
            name: "format",
            reason: "mixed formats within a single .dat buffer are not supported",
        });
    }

    let n_ch = header.num_signals;
    let total_samples = if header.num_samples > 0 {
        header.num_samples * n_ch
    } else {
        match format {
            WfdbFormat::Format16 => data.len() / 2,
            WfdbFormat::Format212 => (data.len() / 3) * 2,
        }
    };

    let mut raw_samples = Vec::with_capacity(total_samples);
    match format {
        WfdbFormat::Format16 => {
            let required_bytes = total_samples * 2;
            if data.len() < required_bytes {
                return Err(BiosignalError::InsufficientSamples {
                    required: required_bytes,
                    actual: data.len(),
                });
            }
            let (chunks, _) = data[..required_bytes].as_chunks::<2>();
            for &chunk in chunks {
                raw_samples.push(i16::from_le_bytes(chunk));
            }
        }
        WfdbFormat::Format212 => {
            let pairs = total_samples.div_ceil(2);
            let required_bytes = pairs * 3;
            if data.len() < required_bytes {
                return Err(BiosignalError::InsufficientSamples {
                    required: required_bytes,
                    actual: data.len(),
                });
            }
            let (chunks, _) = data[..required_bytes].as_chunks::<3>();
            for &chunk in chunks {
                let b0 = chunk[0] as u16;
                let b1 = chunk[1] as u16;
                let b2 = chunk[2] as u16;
                let s0 = sign_extend_12bit(b0 | ((b1 & 0x000F) << 8));
                raw_samples.push(s0);
                if raw_samples.len() < total_samples {
                    let s1 = sign_extend_12bit(b2 | ((b1 & 0x00F0) << 4));
                    raw_samples.push(s1);
                }
            }
        }
    }

    let n_samples = raw_samples.len() / n_ch;
    let mut channels: Vec<Vec<f64>> = (0..n_ch).map(|_| Vec::with_capacity(n_samples)).collect();

    for frame in raw_samples.chunks_exact(n_ch) {
        for (ch, &raw) in frame.iter().enumerate() {
            let spec = &header.signals[ch];
            let phys = (raw as i32 - spec.baseline) as f64 / spec.adc_gain;
            channels[ch].push(phys);
        }
    }

    let mut out_header = header.clone();
    out_header.num_samples = n_samples;

    Ok(WfdbRecord {
        header: out_header,
        channels,
    })
}

/// Encodes physical-unit channel waveforms into interleaved WFDB `.dat` bytes according to `header`.
pub fn write_wfdb_signals(header: &WfdbHeader, channels: &[Vec<f64>]) -> Result<Vec<u8>> {
    if channels.is_empty() || channels.len() != header.signals.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: header.signals.len(),
            actual: channels.len(),
        });
    }
    let n_samples = channels[0].len();
    for ch in channels {
        if ch.len() != n_samples {
            return Err(BiosignalError::LengthMismatch {
                expected: n_samples,
                actual: ch.len(),
            });
        }
        validate_finite(ch)?;
    }

    let format = header.signals[0].format;
    if header.signals.iter().any(|s| s.format != format) {
        return Err(BiosignalError::InvalidParameter {
            name: "format",
            reason: "mixed formats within a single .dat buffer are not supported",
        });
    }

    let n_ch = channels.len();
    let total_samples = n_samples * n_ch;
    let mut raw_samples = Vec::with_capacity(total_samples);

    for t in 0..n_samples {
        for (ch_samples, spec) in channels.iter().zip(header.signals.iter()) {
            let raw_f = (ch_samples[t] * spec.adc_gain + spec.baseline as f64).round();
            let raw_i16 = match format {
                WfdbFormat::Format16 => raw_f.clamp(i16::MIN as f64, i16::MAX as f64) as i16,
                WfdbFormat::Format212 => raw_f.clamp(-2048.0, 2047.0) as i16,
            };
            raw_samples.push(raw_i16);
        }
    }

    match format {
        WfdbFormat::Format16 => {
            let mut bytes = Vec::with_capacity(total_samples * 2);
            for raw in raw_samples {
                bytes.extend_from_slice(&raw.to_le_bytes());
            }
            Ok(bytes)
        }
        WfdbFormat::Format212 => {
            let pairs = total_samples.div_ceil(2);
            let mut bytes = Vec::with_capacity(pairs * 3);
            let mut i = 0;
            while i < raw_samples.len() {
                let u0 = (raw_samples[i] as u16) & 0x0FFF;
                let u1 = if i + 1 < raw_samples.len() {
                    (raw_samples[i + 1] as u16) & 0x0FFF
                } else {
                    0u16
                };
                let b0 = (u0 & 0xFF) as u8;
                let b1 = (((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4)) as u8;
                let b2 = (u1 & 0xFF) as u8;
                bytes.push(b0);
                bytes.push(b1);
                bytes.push(b2);
                i += 2;
            }
            Ok(bytes)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_mit_bih_style_wfdb_header() {
        let hea = "\
100 2 360 650000
100.dat 212 200(1024)/mV 11 1024 995 -22131 0 MLII
100.dat 212 200/mV 11 1024 1011 20052 0 V5
# 69 M 1085 1629 x1
";
        let hdr = parse_wfdb_header(hea).unwrap();
        assert_eq!(hdr.record_name, "100");
        assert_eq!(hdr.num_signals, 2);
        assert_eq!(hdr.sample_rate, 360.0);
        assert_eq!(hdr.num_samples, 650_000);
        assert_eq!(hdr.signals[0].format, WfdbFormat::Format212);
        assert_eq!(hdr.signals[0].adc_gain, 200.0);
        assert_eq!(hdr.signals[0].baseline, 1024);
        assert_eq!(hdr.signals[0].units, "mV");
        assert_eq!(hdr.signals[0].description, "MLII");
        assert_eq!(hdr.signals[1].baseline, 1024);
        assert_eq!(hdr.signals[1].description, "V5");
        assert_eq!(hdr.comments, vec!["69 M 1085 1629 x1"]);
    }

    #[test]
    fn round_trips_format_16_and_format_212_multi_channel_signals() {
        let ch0 = vec![-1.25, -0.5, 0.0, 0.75, 1.45];
        let ch1 = vec![0.3, -0.8, 1.1, -0.2, 0.05];

        for format in [WfdbFormat::Format16, WfdbFormat::Format212] {
            let header = WfdbHeader {
                record_name: "rec01".to_string(),
                num_signals: 2,
                sample_rate: 250.0,
                num_samples: ch0.len(),
                signals: vec![
                    WfdbSignalSpec {
                        file_name: "rec01.dat".to_string(),
                        format,
                        adc_gain: 200.0,
                        baseline: 512,
                        units: "mV".to_string(),
                        adc_resolution_bits: if format == WfdbFormat::Format16 { 16 } else { 12 },
                        adc_zero: 512,
                        initial_value: 0,
                        checksum: 0,
                        block_size: 0,
                        description: "ECG_I".to_string(),
                    },
                    WfdbSignalSpec {
                        file_name: "rec01.dat".to_string(),
                        format,
                        adc_gain: 200.0,
                        baseline: 0,
                        units: "mV".to_string(),
                        adc_resolution_bits: if format == WfdbFormat::Format16 { 16 } else { 12 },
                        adc_zero: 0,
                        initial_value: 0,
                        checksum: 0,
                        block_size: 0,
                        description: "ECG_II".to_string(),
                    },
                ],
                comments: vec!["Synthetic round-trip".to_string()],
            };

            let hea_text = write_wfdb_header(&header).unwrap();
            let parsed_hdr = parse_wfdb_header(&hea_text).unwrap();
            let bytes = write_wfdb_signals(&parsed_hdr, &[ch0.clone(), ch1.clone()]).unwrap();
            let rec = parse_wfdb_signals(&parsed_hdr, &bytes).unwrap();

            assert_eq!(rec.channels.len(), 2);
            for (orig, dec) in ch0.iter().zip(rec.channels[0].iter()) {
                assert!((orig - dec).abs() <= 0.005, "format {format:?}: {orig} vs {dec}");
            }
            for (orig, dec) in ch1.iter().zip(rec.channels[1].iter()) {
                assert!((orig - dec).abs() <= 0.005, "format {format:?}: {orig} vs {dec}");
            }
        }
    }

    #[test]
    fn rejects_unsupported_format_and_truncated_data() {
        let bad_hea = "x 1 250 10\nx.dat 80 200/mV 8 0 0 0 0 Ch1\n";
        assert!(parse_wfdb_header(bad_hea).is_err());

        let valid_hea = "x 1 250 10\nx.dat 212 200/mV 12 0 0 0 0 Ch1\n";
        let hdr = parse_wfdb_header(valid_hea).unwrap();
        assert!(parse_wfdb_signals(&hdr, &[0u8; 4]).is_err());
    }
}
