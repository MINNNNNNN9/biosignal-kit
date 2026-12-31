//! Full EDF+C (Continuous) multi-rate signal + embedded `EDF Annotations` binary file
//! serializer and parser (Kemp & Olivan, 2003).

use crate::error::{BiosignalError, Result};
use crate::io::edf::{parse_edf, EdfHeader, EdfWriteMeta};
use crate::io::edf_plus::{parse_edf_plus_tals, write_edf_plus_tals, EdfAnnotation};
use crate::signal::Signal;

/// Decoded EDF+C file separating physical-unit signals from parsed `EDF Annotations` TAL events.
#[derive(Debug, Clone, PartialEq)]
pub struct EdfPlusFile {
    /// Parsed EDF+ header (`reserved` starts with `"EDF+C"` or `"EDF+D"`).
    pub header: EdfHeader,
    /// Decoded physical-unit signals (excluding the `EDF Annotations` channel).
    pub signals: Vec<Signal>,
    /// Chronological clinical/sleep annotations decoded from the `EDF Annotations` channel.
    pub annotations: Vec<EdfAnnotation>,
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

/// Encodes one or more multi-rate [`Signal`] channels plus timestamped [`EdfAnnotation`] events
/// into a standards-compliant EDF+C binary buffer containing an `EDF Annotations` TAL channel.
pub fn write_edf_plus(
    meta: &EdfWriteMeta,
    signals: &[&Signal],
    annotations: &[EdfAnnotation],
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

    let n_phys = signals.len();
    let mut spr_list = Vec::with_capacity(n_phys + 1);
    let mut phys_ranges = Vec::with_capacity(n_phys);
    let mut num_records: Option<usize> = None;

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
            pmin = pmin.min(v);
            pmax = pmax.max(v);
        }
        if (pmax - pmin).abs() < 1e-12 {
            pmin -= 1.0;
            pmax += 1.0;
        }
        spr_list.push(spr);
        phys_ranges.push((pmin, pmax));
    }

    let n_records = num_records.unwrap_or(0);

    // Partition annotations into their corresponding data records.
    let mut per_record_anns: Vec<Vec<EdfAnnotation>> = vec![Vec::new(); n_records];
    for ann in annotations {
        let rec_idx = if ann.onset_secs <= 0.0 {
            0
        } else {
            ((ann.onset_secs / record_duration_secs).floor() as usize).min(n_records - 1)
        };
        per_record_anns[rec_idx].push(ann.clone());
    }

    // Pre-encode TAL blocks to determine the uniform byte width for the EDF Annotations channel.
    let mut raw_tals = Vec::with_capacity(n_records);
    let mut max_tal_bytes = 2usize;
    for (rec, anns) in per_record_anns.iter().enumerate() {
        let onset = rec as f64 * record_duration_secs;
        let tal = write_edf_plus_tals(Some(onset), anns, None)?;
        max_tal_bytes = max_tal_bytes.max(tal.len());
        raw_tals.push(tal);
    }
    let tal_samples_per_record = max_tal_bytes.div_ceil(2);
    let tal_bytes_per_record = tal_samples_per_record * 2;
    spr_list.push(tal_samples_per_record);

    let ns = n_phys + 1;
    let header_bytes = 256 * (1 + ns);
    let bytes_per_record: usize = spr_list.iter().sum::<usize>() * 2;
    let mut buf = Vec::with_capacity(header_bytes + n_records * bytes_per_record);

    // Fixed 256-byte general header with EDF+C marker
    push_ascii_field(&mut buf, "0", 8);
    push_ascii_field(&mut buf, &meta.patient_id, 80);
    push_ascii_field(&mut buf, &meta.recording_id, 80);
    push_ascii_field(&mut buf, &meta.start_date, 8);
    push_ascii_field(&mut buf, &meta.start_time, 8);
    push_ascii_field(&mut buf, &header_bytes.to_string(), 8);
    push_ascii_field(&mut buf, "EDF+C", 44);
    push_ascii_field(&mut buf, &n_records.to_string(), 8);
    push_ascii_field(&mut buf, &format_edf_f64(record_duration_secs, 8), 8);
    push_ascii_field(&mut buf, &ns.to_string(), 4);

    // Labels
    for (idx, sig) in signals.iter().enumerate() {
        let label = sig
            .label()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("CH{idx}"));
        push_ascii_field(&mut buf, &label, 16);
    }
    push_ascii_field(&mut buf, "EDF Annotations", 16);

    // Transducers
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 80);
    }

    // Physical dimensions
    for sig in signals {
        push_ascii_field(&mut buf, sig.unit().unwrap_or("au"), 8);
    }
    push_ascii_field(&mut buf, "", 8);

    // Physical min / max
    for &(pmin, _) in &phys_ranges {
        push_ascii_field(&mut buf, &format_edf_f64(pmin, 8), 8);
    }
    push_ascii_field(&mut buf, "-1", 8);
    for &(_, pmax) in &phys_ranges {
        push_ascii_field(&mut buf, &format_edf_f64(pmax, 8), 8);
    }
    push_ascii_field(&mut buf, "1", 8);

    // Digital min / max
    for _ in 0..ns {
        push_ascii_field(&mut buf, "-32768", 8);
    }
    for _ in 0..ns {
        push_ascii_field(&mut buf, "32767", 8);
    }

    // Prefiltering
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 80);
    }

    // Samples per record
    for &spr in &spr_list {
        push_ascii_field(&mut buf, &spr.to_string(), 8);
    }

    // Signal reserved
    for _ in 0..ns {
        push_ascii_field(&mut buf, "", 32);
    }

    // Interleaved data records
    for (rec, tal) in raw_tals.iter().enumerate() {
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
        buf.extend_from_slice(tal);
        if tal.len() < tal_bytes_per_record {
            buf.resize(buf.len() + (tal_bytes_per_record - tal.len()), 0u8);
        }
    }

    Ok(buf)
}

/// Parses an EDF+ binary buffer into physical-unit [`Signal`]s and decoded [`EdfAnnotation`]s.
pub fn parse_edf_plus(bytes: &[u8]) -> Result<EdfPlusFile> {
    let base = parse_edf(bytes)?;
    let header = base.header;

    let mut signals = Vec::new();
    let mut ann_channel_indices = Vec::new();
    for (idx, (sig_hdr, sig)) in header.signals.iter().zip(base.signals).enumerate() {
        if sig_hdr.label == "EDF Annotations" {
            ann_channel_indices.push(idx);
        } else {
            signals.push(sig);
        }
    }

    let mut annotations = Vec::new();
    if !ann_channel_indices.is_empty() {
        let bytes_per_record: usize = header.signals.iter().map(|s| s.samples_per_record * 2).sum();
        let payload = &bytes[header.header_bytes..];
        let n_records = if header.num_data_records < 0 {
            payload.len().checked_div(bytes_per_record).unwrap_or(0)
        } else {
            header.num_data_records as usize
        };

        let mut pos = 0usize;
        for _ in 0..n_records {
            for (ch, sig_hdr) in header.signals.iter().enumerate() {
                let byte_len = sig_hdr.samples_per_record * 2;
                let slice = &payload[pos..pos + byte_len];
                pos += byte_len;
                if ann_channel_indices.contains(&ch) {
                    let tal_rec = parse_edf_plus_tals(slice)?;
                    annotations.extend(tal_rec.annotations);
                }
            }
        }
    }

    Ok(EdfPlusFile {
        header,
        signals,
        annotations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::sine_wave;

    #[test]
    fn round_trips_multirate_edf_plus_file_with_embedded_annotations() {
        let eeg = sine_wave(10.0, 50.0, 0.0, 4.0, 256.0)
            .unwrap()
            .with_label("EEG C3-A2")
            .with_unit("uV");
        let spo2 = sine_wave(0.1, 2.0, 0.0, 4.0, 1.0)
            .unwrap()
            .with_label("SpO2")
            .with_unit("%");
        let anns = vec![
            EdfAnnotation {
                onset_secs: 0.0,
                duration_secs: Some(2.0),
                description: "Sleep stage N2".to_string(),
            },
            EdfAnnotation {
                onset_secs: 2.5,
                duration_secs: Some(1.0),
                description: "Spindle".to_string(),
            },
        ];

        let bytes = write_edf_plus(&EdfWriteMeta::default(), &[&eeg, &spo2], &anns, 1.0).unwrap();
        let parsed = parse_edf_plus(&bytes).unwrap();

        assert_eq!(parsed.header.reserved, "EDF+C");
        assert_eq!(parsed.signals.len(), 2);
        assert!((parsed.signals[0].sample_rate() - 256.0).abs() < 1e-9);
        assert!((parsed.signals[1].sample_rate() - 1.0).abs() < 1e-9);
        assert_eq!(parsed.annotations, anns);
    }
}
