//! EDF+ Time-stamped Annotations List (TAL) parser and serializer (Kemp & Olivan, 2003).

use crate::error::{BiosignalError, Result};

const TAL_SEP_ANNOTATION: u8 = 0x14;
const TAL_SEP_DURATION: u8 = 0x15;
const TAL_TERMINATOR: u8 = 0x00;

/// A single clinical or sleep-staging event annotation from an EDF+ TAL block.
#[derive(Debug, Clone, PartialEq)]
pub struct EdfAnnotation {
    /// Event onset in seconds relative to the start of the recording.
    pub onset_secs: f64,
    /// Optional event duration in seconds.
    pub duration_secs: Option<f64>,
    /// UTF-8 event description (e.g., `"Sleep stage N2"`, `"Obstructive Apnea"`).
    pub description: String,
}

/// Parsed contents of an EDF+ TAL byte buffer (one or more data records).
#[derive(Debug, Clone, PartialEq)]
pub struct TalRecord {
    /// Start time (seconds) of the data record from the time-keeping TAL, if present.
    pub record_onset_secs: Option<f64>,
    /// All non-empty event annotations extracted in chronological/stream order.
    pub annotations: Vec<EdfAnnotation>,
}

fn parse_onset_and_duration(header: &str) -> Result<(f64, Option<f64>)> {
    if !header.starts_with('+') && !header.starts_with('-') {
        return Err(BiosignalError::InvalidParameter {
            name: "tal_onset",
            reason: "EDF+ TAL onset must begin with '+' or '-'",
        });
    }
    let (onset_str, dur_opt) = match header.split_once(TAL_SEP_DURATION as char) {
        Some((o, d)) => (o, Some(d)),
        None => (header, None),
    };

    let onset = onset_str
        .parse::<f64>()
        .map_err(|_| BiosignalError::InvalidParameter {
            name: "tal_onset",
            reason: "invalid float onset in EDF+ TAL",
        })?;
    if !onset.is_finite() {
        return Err(BiosignalError::InvalidParameter {
            name: "tal_onset",
            reason: "EDF+ TAL onset must be finite",
        });
    }

    let duration = match dur_opt {
        Some(d_str) if !d_str.is_empty() => {
            let d = d_str
                .parse::<f64>()
                .map_err(|_| BiosignalError::InvalidParameter {
                    name: "tal_duration",
                    reason: "invalid float duration in EDF+ TAL",
                })?;
            if !d.is_finite() || d < 0.0 {
                return Err(BiosignalError::InvalidParameter {
                    name: "tal_duration",
                    reason: "EDF+ TAL duration must be finite and >= 0",
                });
            }
            Some(d)
        }
        _ => None,
    };

    Ok((onset, duration))
}

/// Parses an EDF+ Time-stamped Annotations List (TAL) raw byte buffer.
///
/// Supports multiple TAL entries, multiple `\x14`-delimited descriptions per TAL,
/// optional `\x15` durations, time-keeping TALs (`+onset\x14\x14\x00`), and trailing NUL padding.
pub fn parse_edf_plus_tals(bytes: &[u8]) -> Result<TalRecord> {
    let mut record_onset_secs = None;
    let mut annotations = Vec::new();

    for raw_tal in bytes.split(|&b| b == TAL_TERMINATOR) {
        if raw_tal.is_empty() {
            continue;
        }
        let tal_str = std::str::from_utf8(raw_tal).map_err(|_| BiosignalError::InvalidParameter {
            name: "tal_bytes",
            reason: "EDF+ TAL block contains invalid UTF-8",
        })?;

        let mut parts = tal_str.split(TAL_SEP_ANNOTATION as char);
        let timestamp_part = parts.next().ok_or(BiosignalError::InvalidParameter {
            name: "tal_bytes",
            reason: "missing timestamp in EDF+ TAL entry",
        })?;

        let (onset, duration) = parse_onset_and_duration(timestamp_part)?;
        let mut had_non_empty_desc = false;

        for desc in parts {
            if !desc.is_empty() {
                had_non_empty_desc = true;
                annotations.push(EdfAnnotation {
                    onset_secs: onset,
                    duration_secs: duration,
                    description: desc.to_string(),
                });
            }
        }

        if !had_non_empty_desc && record_onset_secs.is_none() {
            record_onset_secs = Some(onset);
        }
    }

    Ok(TalRecord {
        record_onset_secs,
        annotations,
    })
}

fn format_signed_onset(onset: f64) -> String {
    if onset >= 0.0 {
        format!("+{onset}")
    } else {
        format!("{onset}")
    }
}

/// Serializes an optional data-record time-keeping onset and event annotations into an
/// EDF+ TAL byte buffer.
///
/// If `fixed_byte_len` is `Some(len)`, the output is NUL-padded to exactly `len` bytes
/// (returning an error if the serialized TAL exceeds `len`). Otherwise, pads to an even
/// byte count for 16-bit EDF sample alignment.
pub fn write_edf_plus_tals(
    record_onset_secs: Option<f64>,
    annotations: &[EdfAnnotation],
    fixed_byte_len: Option<usize>,
) -> Result<Vec<u8>> {
    let mut buf = Vec::new();

    if let Some(rec_onset) = record_onset_secs {
        if !rec_onset.is_finite() {
            return Err(BiosignalError::InvalidParameter {
                name: "record_onset_secs",
                reason: "must be finite",
            });
        }
        buf.extend_from_slice(format_signed_onset(rec_onset).as_bytes());
        buf.push(TAL_SEP_ANNOTATION);
        buf.push(TAL_SEP_ANNOTATION);
        buf.push(TAL_TERMINATOR);
    }

    for ann in annotations {
        if !ann.onset_secs.is_finite() {
            return Err(BiosignalError::InvalidParameter {
                name: "onset_secs",
                reason: "annotation onset must be finite",
            });
        }
        if let Some(d) = ann.duration_secs {
            if !d.is_finite() || d < 0.0 {
                return Err(BiosignalError::InvalidParameter {
                    name: "duration_secs",
                    reason: "annotation duration must be finite and >= 0",
                });
            }
        }
        if ann
            .description
            .bytes()
            .any(|b| b == TAL_TERMINATOR || b == TAL_SEP_ANNOTATION || b == TAL_SEP_DURATION)
        {
            return Err(BiosignalError::InvalidParameter {
                name: "description",
                reason: "EDF+ annotation description must not contain 0x00, 0x14, or 0x15 bytes",
            });
        }

        buf.extend_from_slice(format_signed_onset(ann.onset_secs).as_bytes());
        if let Some(d) = ann.duration_secs {
            buf.push(TAL_SEP_DURATION);
            buf.extend_from_slice(format!("{d}").as_bytes());
        }
        buf.push(TAL_SEP_ANNOTATION);
        buf.extend_from_slice(ann.description.as_bytes());
        buf.push(TAL_SEP_ANNOTATION);
        buf.push(TAL_TERMINATOR);
    }

    if let Some(target_len) = fixed_byte_len {
        if buf.len() > target_len {
            return Err(BiosignalError::InvalidParameter {
                name: "fixed_byte_len",
                reason: "serialized EDF+ TAL exceeds requested fixed_byte_len",
            });
        }
        buf.resize(target_len, TAL_TERMINATOR);
    } else if !buf.len().is_multiple_of(2) {
        buf.push(TAL_TERMINATOR);
    }

    Ok(buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_multi_annotation_edf_plus_tal_block_with_timekeeping() {
        let mut raw = Vec::new();
        raw.extend_from_slice(b"+30\x14\x14\x00");
        raw.extend_from_slice(b"+30\x1530\x14Sleep stage N2\x14K-complex\x14\x00");
        raw.extend_from_slice(b"+42.5\x1514.2\x14Obstructive Apnea\x14\x00\x00\x00");

        let parsed = parse_edf_plus_tals(&raw).unwrap();
        assert_eq!(parsed.record_onset_secs, Some(30.0));
        assert_eq!(parsed.annotations.len(), 3);
        assert_eq!(parsed.annotations[0].description, "Sleep stage N2");
        assert_eq!(parsed.annotations[0].duration_secs, Some(30.0));
        assert_eq!(parsed.annotations[1].description, "K-complex");
        assert_eq!(parsed.annotations[1].onset_secs, 30.0);
        assert_eq!(parsed.annotations[2].description, "Obstructive Apnea");
        assert!((parsed.annotations[2].onset_secs - 42.5).abs() < 1e-12);
        assert!((parsed.annotations[2].duration_secs.unwrap() - 14.2).abs() < 1e-12);
    }

    #[test]
    fn round_trips_edf_plus_tals_with_fixed_padding() {
        let events = vec![
            EdfAnnotation {
                onset_secs: 0.0,
                duration_secs: Some(30.0),
                description: "Sleep stage W".into(),
            },
            EdfAnnotation {
                onset_secs: 18.75,
                duration_secs: None,
                description: "Arousal".into(),
            },
        ];

        let encoded = write_edf_plus_tals(Some(0.0), &events, Some(128)).unwrap();
        assert_eq!(encoded.len(), 128);

        let decoded = parse_edf_plus_tals(&encoded).unwrap();
        assert_eq!(decoded.record_onset_secs, Some(0.0));
        assert_eq!(decoded.annotations, events);
    }

    #[test]
    fn rejects_invalid_tal_syntax_and_control_bytes() {
        assert!(parse_edf_plus_tals(b"30\x14MissingSign\x14\x00").is_err());
        let bad = EdfAnnotation {
            onset_secs: 1.0,
            duration_secs: None,
            description: "Bad\x14Event".into(),
        };
        assert!(write_edf_plus_tals(None, &[bad], None).is_err());
    }
}
