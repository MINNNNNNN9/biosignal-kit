//! PhysioNet WFDB binary annotation (`.atr`) reader and writer following the standard
//! MIT-BIH 16-bit packed annotation format (`A` 6-bit code + `I` 10-bit delta, plus
//! `SKIP`, `NUM`, `SUB`, `CHN`, and `AUX` extension records).

use crate::error::{BiosignalError, Result};

const CODE_SKIP: u8 = 59;
const CODE_NUM: u8 = 60;
const CODE_SUB: u8 = 61;
const CODE_CHN: u8 = 62;
const CODE_AUX: u8 = 63;

/// Standard PhysioNet / MIT-BIH WFDB annotation codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WfdbAnnotationCode {
    /// Normal beat (`N`, code 1).
    Normal,
    /// Left bundle branch block beat (`L`, code 2).
    Lbbb,
    /// Right bundle branch block beat (`R`, code 3).
    Rbbb,
    /// Aberrated atrial premature beat (`a`, code 4).
    AberratedAtrial,
    /// Premature ventricular contraction (`V`, code 5).
    Pvc,
    /// Fusion of ventricular and normal beat (`F`, code 6).
    Fusion,
    /// Nodal (junctional) premature beat (`J`, code 7).
    NodalPremature,
    /// Atrial premature beat (`A`, code 8).
    AtrialPremature,
    /// Supraventricular premature or ectopic beat (`S`, code 9).
    SupraventricularPremature,
    /// Ventricular escape beat (`E`, code 10).
    VentricularEscape,
    /// Nodal (junctional) escape beat (`j`, code 11).
    NodalEscape,
    /// Paced beat (`/`, code 12).
    Paced,
    /// Unclassifiable beat (`Q`, code 13).
    Unclassifiable,
    /// Signal quality change (`~`, code 14).
    SignalQualityChange,
    /// Isolated QRS-like artifact (`|`, code 16).
    IsolatedQrsArtifact,
    /// ST segment change (`s`, code 18).
    StChange,
    /// T-wave change (`T`, code 19).
    TChange,
    /// Systole (`*`, code 20).
    Systole,
    /// Diastole (`D`, code 21).
    Diastole,
    /// Comment annotation (`"`, code 22).
    Comment,
    /// Bundle branch block beat, unspecified (`B`, code 25).
    BundleBranchBlock,
    /// Rhythm change (`+`, code 28).
    RhythmChange,
    /// Atrial escape beat (`e`, code 34).
    AtrialEscape,
    /// Fusion of paced and normal beat (`f`, code 38).
    FusionPacedNormal,
    /// Any other valid WFDB annotation code (`1..=49`).
    Other(u8),
}

impl WfdbAnnotationCode {
    /// Converts a numeric WFDB annotation code (`1..=49`) into a [`WfdbAnnotationCode`].
    pub fn from_code(code: u8) -> Result<Self> {
        if code == 0 || code > 49 {
            return Err(BiosignalError::InvalidParameter {
                name: "code",
                reason: "WFDB annotation code must be in 1..=49",
            });
        }
        Ok(match code {
            1 => Self::Normal,
            2 => Self::Lbbb,
            3 => Self::Rbbb,
            4 => Self::AberratedAtrial,
            5 => Self::Pvc,
            6 => Self::Fusion,
            7 => Self::NodalPremature,
            8 => Self::AtrialPremature,
            9 => Self::SupraventricularPremature,
            10 => Self::VentricularEscape,
            11 => Self::NodalEscape,
            12 => Self::Paced,
            13 => Self::Unclassifiable,
            14 => Self::SignalQualityChange,
            16 => Self::IsolatedQrsArtifact,
            18 => Self::StChange,
            19 => Self::TChange,
            20 => Self::Systole,
            21 => Self::Diastole,
            22 => Self::Comment,
            25 => Self::BundleBranchBlock,
            28 => Self::RhythmChange,
            34 => Self::AtrialEscape,
            38 => Self::FusionPacedNormal,
            other => Self::Other(other),
        })
    }

    /// Returns the numeric WFDB annotation code (`1..=49`).
    pub fn code(self) -> u8 {
        match self {
            Self::Normal => 1,
            Self::Lbbb => 2,
            Self::Rbbb => 3,
            Self::AberratedAtrial => 4,
            Self::Pvc => 5,
            Self::Fusion => 6,
            Self::NodalPremature => 7,
            Self::AtrialPremature => 8,
            Self::SupraventricularPremature => 9,
            Self::VentricularEscape => 10,
            Self::NodalEscape => 11,
            Self::Paced => 12,
            Self::Unclassifiable => 13,
            Self::SignalQualityChange => 14,
            Self::IsolatedQrsArtifact => 16,
            Self::StChange => 18,
            Self::TChange => 19,
            Self::Systole => 20,
            Self::Diastole => 21,
            Self::Comment => 22,
            Self::BundleBranchBlock => 25,
            Self::RhythmChange => 28,
            Self::AtrialEscape => 34,
            Self::FusionPacedNormal => 38,
            Self::Other(c) => c,
        }
    }

    /// Returns the canonical PhysioNet mnemonic symbol for this annotation code.
    pub fn symbol(self) -> &'static str {
        match self {
            Self::Normal => "N",
            Self::Lbbb => "L",
            Self::Rbbb => "R",
            Self::AberratedAtrial => "a",
            Self::Pvc => "V",
            Self::Fusion => "F",
            Self::NodalPremature => "J",
            Self::AtrialPremature => "A",
            Self::SupraventricularPremature => "S",
            Self::VentricularEscape => "E",
            Self::NodalEscape => "j",
            Self::Paced => "/",
            Self::Unclassifiable => "Q",
            Self::SignalQualityChange => "~",
            Self::IsolatedQrsArtifact => "|",
            Self::StChange => "s",
            Self::TChange => "T",
            Self::Systole => "*",
            Self::Diastole => "D",
            Self::Comment => "\"",
            Self::BundleBranchBlock => "B",
            Self::RhythmChange => "+",
            Self::AtrialEscape => "e",
            Self::FusionPacedNormal => "f",
            Self::Other(_) => "?",
        }
    }

    /// Returns `true` if this annotation represents a cardiac beat per AAMI / MIT-BIH rules.
    pub fn is_beat(self) -> bool {
        matches!(
            self,
            Self::Normal
                | Self::Lbbb
                | Self::Rbbb
                | Self::AberratedAtrial
                | Self::Pvc
                | Self::Fusion
                | Self::NodalPremature
                | Self::AtrialPremature
                | Self::SupraventricularPremature
                | Self::VentricularEscape
                | Self::NodalEscape
                | Self::Paced
                | Self::Unclassifiable
                | Self::BundleBranchBlock
                | Self::AtrialEscape
                | Self::FusionPacedNormal
        )
    }
}

/// A single PhysioNet WFDB annotation entry from an `.atr` file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WfdbAnnotation {
    /// Sample index from the start of the record.
    pub sample: usize,
    /// Annotation type code.
    pub code: WfdbAnnotationCode,
    /// Annotation subtype (`SUB`, default `0`).
    pub subtyp: i8,
    /// Signal channel number (`CHN`, default `0`).
    pub chan: u8,
    /// Numeric modifier (`NUM`, default `0`).
    pub num: i8,
    /// Optional auxiliary text (`AUX`, e.g., `"(N"`, `"(AFIB"`).
    pub aux: Option<String>,
}

impl WfdbAnnotation {
    /// Creates a standard annotation at `sample` with default `subtyp = 0`, `chan = 0`, `num = 0`, `aux = None`.
    pub fn new(sample: usize, code: WfdbAnnotationCode) -> Self {
        Self {
            sample,
            code,
            subtyp: 0,
            chan: 0,
            num: 0,
            aux: None,
        }
    }
}

/// Parses a binary PhysioNet WFDB annotation (`.atr`) byte buffer into a list of [`WfdbAnnotation`]s.
pub fn parse_wfdb_annotations(bytes: &[u8]) -> Result<Vec<WfdbAnnotation>> {
    if bytes.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if bytes.len() % 2 != 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "bytes",
            reason: "WFDB .atr buffer must have an even number of bytes",
        });
    }

    let mut annotations: Vec<WfdbAnnotation> = Vec::new();
    let mut current_time: i64 = 0;
    let mut current_chan: u8 = 0;
    let mut current_num: i8 = 0;
    let mut pos = 0usize;

    while pos + 2 <= bytes.len() {
        let word = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]);
        pos += 2;

        if word == 0 {
            break; // Standard WFDB EOF marker
        }

        let code = (word >> 10) as u8;
        let interval = (word & 0x03FF) as i64;

        match code {
            CODE_SKIP => {
                if pos + 4 > bytes.len() {
                    return Err(BiosignalError::InsufficientSamples {
                        required: pos + 4,
                        actual: bytes.len(),
                    });
                }
                // WFDB SKIP stores a 32-bit signed integer in PDP-11 middle-endian order:
                // high 16-bit word (LE) followed by low 16-bit word (LE).
                let hi = u16::from_le_bytes([bytes[pos], bytes[pos + 1]]) as u32;
                let lo = u16::from_le_bytes([bytes[pos + 2], bytes[pos + 3]]) as u32;
                pos += 4;
                let skip = ((hi << 16) | lo) as i32;
                current_time += skip as i64;
            }
            CODE_NUM => {
                current_num = (interval & 0xFF) as i8;
                if let Some(last) = annotations.last_mut() {
                    last.num = current_num;
                }
            }
            CODE_SUB => {
                let sub = (interval & 0xFF) as i8;
                if let Some(last) = annotations.last_mut() {
                    last.subtyp = sub;
                }
            }
            CODE_CHN => {
                current_chan = (interval & 0xFF) as u8;
                if let Some(last) = annotations.last_mut() {
                    last.chan = current_chan;
                }
            }
            CODE_AUX => {
                let len = interval as usize;
                let padded_len = if len % 2 == 1 { len + 1 } else { len };
                if pos + padded_len > bytes.len() {
                    return Err(BiosignalError::InsufficientSamples {
                        required: pos + padded_len,
                        actual: bytes.len(),
                    });
                }
                let raw_aux = &bytes[pos..pos + len];
                pos += padded_len;
                let text = String::from_utf8_lossy(raw_aux)
                    .trim_end_matches('\0')
                    .to_string();
                if let Some(last) = annotations.last_mut() {
                    last.aux = Some(text);
                }
            }
            c if (1..=49).contains(&c) => {
                current_time += interval;
                if current_time < 0 {
                    return Err(BiosignalError::InvalidParameter {
                        name: "sample",
                        reason: "WFDB annotation timestamp became negative",
                    });
                }
                let ann_code = WfdbAnnotationCode::from_code(c)?;
                annotations.push(WfdbAnnotation {
                    sample: current_time as usize,
                    code: ann_code,
                    subtyp: 0,
                    chan: current_chan,
                    num: current_num,
                    aux: None,
                });
            }
            _ => {
                return Err(BiosignalError::InvalidParameter {
                    name: "code",
                    reason: "unsupported or reserved WFDB annotation code",
                });
            }
        }
    }

    Ok(annotations)
}

/// Serializes a list of [`WfdbAnnotation`]s into a binary PhysioNet WFDB `.atr` byte buffer.
///
/// Annotations must be ordered by non-decreasing `sample` index.
pub fn write_wfdb_annotations(annotations: &[WfdbAnnotation]) -> Result<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(annotations.len() * 4 + 2);
    let mut prev_time: usize = 0;
    let mut cur_chan: u8 = 0;
    let mut cur_num: i8 = 0;

    for ann in annotations {
        if ann.sample < prev_time {
            return Err(BiosignalError::InvalidParameter {
                name: "sample",
                reason: "WFDB annotations must be sorted in non-decreasing sample order",
            });
        }
        let code_u8 = ann.code.code();
        if code_u8 == 0 || code_u8 > 49 {
            return Err(BiosignalError::InvalidParameter {
                name: "code",
                reason: "WFDB annotation code must be in 1..=49",
            });
        }

        let delta = ann.sample - prev_time;
        if delta > 1023 {
            let skip = i32::try_from(delta).map_err(|_| BiosignalError::InvalidParameter {
                name: "sample",
                reason: "sample delta exceeds 32-bit WFDB SKIP range",
            })?;
            let skip_u32 = skip as u32;
            let hi = (skip_u32 >> 16) as u16;
            let lo = (skip_u32 & 0xFFFF) as u16;
            let skip_word = (CODE_SKIP as u16) << 10;
            out.extend_from_slice(&skip_word.to_le_bytes());
            out.extend_from_slice(&hi.to_le_bytes());
            out.extend_from_slice(&lo.to_le_bytes());

            let ann_word = (code_u8 as u16) << 10;
            out.extend_from_slice(&ann_word.to_le_bytes());
        } else {
            let ann_word = ((code_u8 as u16) << 10) | (delta as u16 & 0x03FF);
            out.extend_from_slice(&ann_word.to_le_bytes());
        }
        prev_time = ann.sample;

        if ann.subtyp != 0 {
            let word = ((CODE_SUB as u16) << 10) | ((ann.subtyp as u8) as u16);
            out.extend_from_slice(&word.to_le_bytes());
        }
        if ann.chan != cur_chan {
            cur_chan = ann.chan;
            let word = ((CODE_CHN as u16) << 10) | (cur_chan as u16);
            out.extend_from_slice(&word.to_le_bytes());
        }
        if ann.num != cur_num {
            cur_num = ann.num;
            let word = ((CODE_NUM as u16) << 10) | ((cur_num as u8) as u16);
            out.extend_from_slice(&word.to_le_bytes());
        }
        if let Some(ref aux) = ann.aux {
            let raw = aux.as_bytes();
            if raw.len() > 1023 {
                return Err(BiosignalError::InvalidParameter {
                    name: "aux",
                    reason: "WFDB AUX string length must be <= 1023 bytes",
                });
            }
            let word = ((CODE_AUX as u16) << 10) | (raw.len() as u16);
            out.extend_from_slice(&word.to_le_bytes());
            out.extend_from_slice(raw);
            if raw.len() % 2 == 1 {
                out.push(0);
            }
        }
    }

    // Standard 2-byte zero EOF terminator
    out.extend_from_slice(&0u16.to_le_bytes());
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_wfdb_atr_with_skips_modifiers_and_aux_strings() {
        let anns = vec![
            WfdbAnnotation {
                sample: 18,
                code: WfdbAnnotationCode::RhythmChange,
                subtyp: 0,
                chan: 0,
                num: 0,
                aux: Some("(N".to_string()),
            },
            WfdbAnnotation::new(77, WfdbAnnotationCode::Normal),
            WfdbAnnotation {
                sample: 370,
                code: WfdbAnnotationCode::Pvc,
                subtyp: 2,
                chan: 1,
                num: 3,
                aux: None,
            },
            // Large gap (> 1023 samples) triggers SKIP record
            WfdbAnnotation {
                sample: 5200,
                code: WfdbAnnotationCode::RhythmChange,
                subtyp: 0,
                chan: 0,
                num: 0,
                aux: Some("(AFIB".to_string()), // odd byte length (5) -> padded to 6
            },
            WfdbAnnotation::new(5480, WfdbAnnotationCode::AtrialPremature),
        ];

        let encoded = write_wfdb_annotations(&anns).unwrap();
        assert_eq!(encoded.len() % 2, 0);
        let decoded = parse_wfdb_annotations(&encoded).unwrap();
        assert_eq!(decoded, anns);
        assert!(WfdbAnnotationCode::Normal.is_beat());
        assert!(WfdbAnnotationCode::Pvc.is_beat());
        assert!(!WfdbAnnotationCode::RhythmChange.is_beat());
    }

    #[test]
    fn rejects_unsorted_annotations_and_odd_length_buffers() {
        let unsorted = vec![
            WfdbAnnotation::new(500, WfdbAnnotationCode::Normal),
            WfdbAnnotation::new(200, WfdbAnnotationCode::Normal),
        ];
        assert!(write_wfdb_annotations(&unsorted).is_err());
        assert!(parse_wfdb_annotations(&[0x01, 0x02, 0x03]).is_err());
        assert!(parse_wfdb_annotations(&[]).is_err());
    }
}
