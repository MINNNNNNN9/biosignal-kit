//! Zero-dependency HL7 v3 Annotated ECG (aECG) XML reader and writer for multi-lead
//! clinical ECG waveforms (`MDC_ECG_LEAD_*`) and beat/interval annotations.

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate};

/// A single ECG lead encoded in an HL7 aECG XML document.
#[derive(Debug, Clone, PartialEq)]
pub struct Hl7Lead {
    /// Standard HL7 / IEEE 11073 MDC lead code (e.g., `"MDC_ECG_LEAD_I"`, `"MDC_ECG_LEAD_II"`).
    pub code: String,
    /// Origin offset in microvolts (`uV`, typically `0.0`).
    pub origin_uv: f64,
    /// Scale factor in microvolts per integer digit (`uV`, e.g., `5.0`).
    pub scale_uv: f64,
    /// Physical ECG samples in microvolts (`uV`).
    pub samples_uv: Vec<f64>,
}

/// An interval or beat annotation embedded in an HL7 aECG document.
#[derive(Debug, Clone, PartialEq)]
pub struct Hl7Annotation {
    /// Annotation code (e.g., `"MDC_ECG_TIME_PD_QT"`, `"MDC_ECG_TIME_PD_QRS"`, `"MDC_ECG_HEART_RATE"`).
    pub code: String,
    /// Numeric value in `unit` (e.g., milliseconds or BPM).
    pub value: f64,
    /// Measurement unit (e.g., `"ms"`, `"/min"`).
    pub unit: String,
}

/// Parsed or constructible HL7 v3 Annotated ECG (aECG) document.
#[derive(Debug, Clone, PartialEq)]
pub struct Hl7AecgDocument {
    /// Document unique identifier (`<id root="..."/>`).
    pub document_id: String,
    /// Subject / patient identifier.
    pub subject_id: String,
    /// Recording start timestamp (`YYYYMMDDHHMMSS`).
    pub effective_time_low: String,
    /// Recording end timestamp (`YYYYMMDDHHMMSS`).
    pub effective_time_high: String,
    /// Uniform sampling frequency across leads in Hz.
    pub sample_rate_hz: f64,
    /// Multi-lead ECG waveforms.
    pub leads: Vec<Hl7Lead>,
    /// Derived clinical annotations (QT, QRS, PR, HR, etc.).
    pub annotations: Vec<Hl7Annotation>,
}

fn escape_xml(input: &str) -> String {
    input
        .replace('&', "&amp;")
        .replace('<', "&lt;")
        .replace('>', "&gt;")
        .replace('"', "&quot;")
        .replace('\'', "&apos;")
}

fn unescape_xml(input: &str) -> String {
    input
        .replace("&apos;", "'")
        .replace("&quot;", "\"")
        .replace("&gt;", ">")
        .replace("&lt;", "<")
        .replace("&amp;", "&")
}

/// Serializes an [`Hl7AecgDocument`] into a standards-aligned HL7 v3 `<AnnotatedECG>` XML string.
pub fn write_hl7_aecg(doc: &Hl7AecgDocument) -> Result<String> {
    validate_sample_rate(doc.sample_rate_hz)?;
    if doc.leads.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let expected_len = doc.leads[0].samples_uv.len();
    if expected_len == 0 {
        return Err(BiosignalError::EmptySignal);
    }
    for lead in &doc.leads {
        if lead.samples_uv.len() != expected_len {
            return Err(BiosignalError::LengthMismatch {
                expected: expected_len,
                actual: lead.samples_uv.len(),
            });
        }
        if !lead.scale_uv.is_finite() || lead.scale_uv <= 0.0 || !lead.origin_uv.is_finite() {
            return Err(BiosignalError::InvalidParameter {
                name: "scale_uv/origin_uv",
                reason: "origin_uv must be finite and scale_uv must be finite and > 0.0",
            });
        }
        validate_finite(&lead.samples_uv)?;
    }

    let dt_sec = 1.0 / doc.sample_rate_hz;
    let mut xml = String::with_capacity(2048 + doc.leads.len() * expected_len * 6);
    xml.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    xml.push_str("<AnnotatedECG xmlns=\"urn:hl7-org:v3\" xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\">\n");
    xml.push_str(&format!(
        "  <id root=\"{}\"/>\n",
        escape_xml(&doc.document_id)
    ));
    xml.push_str("  <code code=\"93000\" codeSystem=\"2.16.840.1.113883.6.12\"/>\n");
    xml.push_str("  <effectiveTime>\n");
    xml.push_str(&format!(
        "    <low value=\"{}\"/>\n",
        escape_xml(&doc.effective_time_low)
    ));
    xml.push_str(&format!(
        "    <high value=\"{}\"/>\n",
        escape_xml(&doc.effective_time_high)
    ));
    xml.push_str("  </effectiveTime>\n");
    xml.push_str("  <componentOf>\n    <timepointEvent>\n      <componentOf>\n        <subjectAssignment>\n          <subject>\n            <trialSubject>\n");
    xml.push_str(&format!(
        "              <id extension=\"{}\"/>\n",
        escape_xml(&doc.subject_id)
    ));
    xml.push_str("            </trialSubject>\n          </subject>\n        </subjectAssignment>\n      </componentOf>\n    </timepointEvent>\n  </componentOf>\n");

    xml.push_str("  <component>\n    <series>\n      <component>\n        <sequenceSet>\n");
    // Relative time sequence encoding uniform sample interval
    xml.push_str("          <component>\n            <sequence>\n");
    xml.push_str("              <code code=\"TIME_ABSOLUTE\" codeSystem=\"2.16.840.1.113883.5.4\"/>\n");
    xml.push_str("              <value xsi:type=\"GLIST_TS\">\n");
    xml.push_str(&format!(
        "                <head value=\"{}\"/>\n",
        escape_xml(&doc.effective_time_low)
    ));
    xml.push_str(&format!(
        "                <increment value=\"{dt_sec:.9}\" unit=\"s\"/>\n"
    ));
    xml.push_str("              </value>\n            </sequence>\n          </component>\n");

    for lead in &doc.leads {
        xml.push_str("          <component>\n            <sequence>\n");
        xml.push_str(&format!(
            "              <code code=\"{}\" codeSystem=\"2.16.840.1.113883.6.24\"/>\n",
            escape_xml(&lead.code)
        ));
        xml.push_str("              <value xsi:type=\"SLIST_PQ\">\n");
        xml.push_str(&format!(
            "                <origin value=\"{:.6}\" unit=\"uV\"/>\n",
            lead.origin_uv
        ));
        xml.push_str(&format!(
            "                <scale value=\"{:.6}\" unit=\"uV\"/>\n",
            lead.scale_uv
        ));
        xml.push_str("                <digits>");
        for (idx, &v) in lead.samples_uv.iter().enumerate() {
            if idx > 0 {
                xml.push(' ');
            }
            let dig = ((v - lead.origin_uv) / lead.scale_uv).round() as i64;
            xml.push_str(&dig.to_string());
        }
        xml.push_str("</digits>\n");
        xml.push_str("              </value>\n            </sequence>\n          </component>\n");
    }

    xml.push_str("        </sequenceSet>\n      </component>\n");

    if !doc.annotations.is_empty() {
        xml.push_str("      <subjectOf>\n        <annotationSet>\n");
        for ann in &doc.annotations {
            xml.push_str("          <component>\n            <annotation>\n");
            xml.push_str(&format!(
                "              <code code=\"{}\" codeSystem=\"2.16.840.1.113883.6.24\"/>\n",
                escape_xml(&ann.code)
            ));
            xml.push_str(&format!(
                "              <value xsi:type=\"PQ\" value=\"{:.6}\" unit=\"{}\"/>\n",
                ann.value,
                escape_xml(&ann.unit)
            ));
            xml.push_str("            </annotation>\n          </component>\n");
        }
        xml.push_str("        </annotationSet>\n      </subjectOf>\n");
    }

    xml.push_str("    </series>\n  </component>\n</AnnotatedECG>\n");
    Ok(xml)
}

fn extract_attr(tag: &str, attr: &str) -> Option<String> {
    let needle = format!("{attr}=\"");
    let start = tag.find(&needle)? + needle.len();
    let rest = &tag[start..];
    let end = rest.find('"')?;
    Some(unescape_xml(&rest[..end]))
}

fn extract_tag_slice<'a>(xml: &'a str, open_prefix: &str, close_tag: &str) -> Option<&'a str> {
    let start = xml.find(open_prefix)?;
    let after_open = &xml[start..];
    let gt = after_open.find('>')?;
    let body_start = start + gt + 1;
    let body_rest = &xml[body_start..];
    let end = body_rest.find(close_tag)?;
    Some(&body_rest[..end])
}

fn find_all_blocks<'a>(xml: &'a str, open_tag: &str, close_tag: &str) -> Vec<&'a str> {
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel_start) = xml[cursor..].find(open_tag) {
        let abs_start = cursor + rel_start;
        let after_open = abs_start + open_tag.len();
        if let Some(rel_end) = xml[after_open..].find(close_tag) {
            let abs_end = after_open + rel_end;
            blocks.push(&xml[after_open..abs_end]);
            cursor = abs_end + close_tag.len();
        } else {
            break;
        }
    }
    blocks
}

fn find_element_tag<'a>(xml: &'a str, elem_name: &str) -> Option<&'a str> {
    let needle = format!("<{elem_name}");
    let start = xml.find(&needle)?;
    let rest = &xml[start..];
    let end = rest.find('>')?;
    Some(&rest[..=end])
}

/// Parses an HL7 v3 `<AnnotatedECG>` XML string into an [`Hl7AecgDocument`].
pub fn parse_hl7_aecg(xml: &str) -> Result<Hl7AecgDocument> {
    if !xml.contains("<AnnotatedECG") {
        return Err(BiosignalError::InvalidParameter {
            name: "xml",
            reason: "missing <AnnotatedECG> root element",
        });
    }

    let document_id = find_element_tag(xml, "id")
        .and_then(|t| extract_attr(t, "root"))
        .unwrap_or_default();

    let effective_time_block =
        extract_tag_slice(xml, "<effectiveTime", "</effectiveTime>").unwrap_or("");
    let effective_time_low = find_element_tag(effective_time_block, "low")
        .and_then(|t| extract_attr(t, "value"))
        .unwrap_or_default();
    let effective_time_high = find_element_tag(effective_time_block, "high")
        .and_then(|t| extract_attr(t, "value"))
        .unwrap_or_default();

    let subject_block = extract_tag_slice(xml, "<trialSubject", "</trialSubject>").unwrap_or("");
    let subject_id = find_element_tag(subject_block, "id")
        .and_then(|t| extract_attr(t, "extension"))
        .unwrap_or_default();

    let mut sample_rate_hz: Option<f64> = None;
    let mut leads: Vec<Hl7Lead> = Vec::new();

    for seq in find_all_blocks(xml, "<sequence>", "</sequence>") {
        let code = find_element_tag(seq, "code")
            .and_then(|t| extract_attr(t, "code"))
            .unwrap_or_default();

        if code == "TIME_ABSOLUTE" || code == "TIME_RELATIVE" {
            if let Some(inc_tag) = find_element_tag(seq, "increment") {
                if let Some(val_str) = extract_attr(inc_tag, "value") {
                    let dt: f64 = val_str.parse().map_err(|_| BiosignalError::InvalidParameter {
                        name: "increment",
                        reason: "invalid floating-point time increment in HL7 aECG",
                    })?;
                    let unit = extract_attr(inc_tag, "unit").unwrap_or_else(|| "s".to_string());
                    let dt_sec = match unit.as_str() {
                        "ms" => dt * 1e-3,
                        _ => dt,
                    };
                    if dt_sec > 0.0 && dt_sec.is_finite() {
                        sample_rate_hz = Some(1.0 / dt_sec);
                    }
                }
            }
            continue;
        }

        if let Some(digits_str) = extract_tag_slice(seq, "<digits", "</digits>") {
            let origin_uv: f64 = find_element_tag(seq, "origin")
                .and_then(|t| extract_attr(t, "value"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(0.0);
            let scale_uv: f64 = find_element_tag(seq, "scale")
                .and_then(|t| extract_attr(t, "value"))
                .and_then(|s| s.parse().ok())
                .unwrap_or(1.0);

            let mut samples_uv = Vec::new();
            for tok in digits_str.split_whitespace() {
                let d: i64 = tok.parse().map_err(|_| BiosignalError::InvalidParameter {
                    name: "digits",
                    reason: "invalid integer digit in HL7 aECG lead sequence",
                })?;
                samples_uv.push(origin_uv + (d as f64) * scale_uv);
            }
            leads.push(Hl7Lead {
                code,
                origin_uv,
                scale_uv,
                samples_uv,
            });
        }
    }

    let sample_rate_hz = sample_rate_hz.ok_or(BiosignalError::InvalidParameter {
        name: "increment",
        reason: "missing valid TIME_ABSOLUTE/TIME_RELATIVE increment in HL7 aECG",
    })?;
    if leads.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }

    let mut annotations = Vec::new();
    for ann_block in find_all_blocks(xml, "<annotation>", "</annotation>") {
        let code = find_element_tag(ann_block, "code")
            .and_then(|t| extract_attr(t, "code"))
            .unwrap_or_default();
        if let Some(val_tag) = find_element_tag(ann_block, "value") {
            if let Some(v_str) = extract_attr(val_tag, "value") {
                if let Ok(value) = v_str.parse::<f64>() {
                    let unit = extract_attr(val_tag, "unit").unwrap_or_default();
                    annotations.push(Hl7Annotation { code, value, unit });
                }
            }
        }
    }

    Ok(Hl7AecgDocument {
        document_id,
        subject_id,
        effective_time_low,
        effective_time_high,
        sample_rate_hz,
        leads,
        annotations,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips_multilead_hl7_aecg_xml_with_annotations() {
        let doc = Hl7AecgDocument {
            document_id: "2.16.840.1.113883.3.12345.1".to_string(),
            subject_id: "SUBJ-042".to_string(),
            effective_time_low: "20261231100000".to_string(),
            effective_time_high: "20261231100010".to_string(),
            sample_rate_hz: 500.0,
            leads: vec![
                Hl7Lead {
                    code: "MDC_ECG_LEAD_I".to_string(),
                    origin_uv: 0.0,
                    scale_uv: 5.0,
                    samples_uv: vec![0.0, 25.0, 120.0, -40.0, 15.0],
                },
                Hl7Lead {
                    code: "MDC_ECG_LEAD_II".to_string(),
                    origin_uv: 0.0,
                    scale_uv: 5.0,
                    samples_uv: vec![5.0, 40.0, 250.0, -60.0, 30.0],
                },
            ],
            annotations: vec![
                Hl7Annotation {
                    code: "MDC_ECG_TIME_PD_QT".to_string(),
                    value: 412.5,
                    unit: "ms".to_string(),
                },
                Hl7Annotation {
                    code: "MDC_ECG_HEART_RATE".to_string(),
                    value: 68.0,
                    unit: "/min".to_string(),
                },
            ],
        };

        let xml = write_hl7_aecg(&doc).unwrap();
        assert!(xml.contains("<AnnotatedECG"));
        assert!(xml.contains("MDC_ECG_LEAD_I"));
        assert!(xml.contains("MDC_ECG_TIME_PD_QT"));

        let parsed = parse_hl7_aecg(&xml).unwrap();
        assert_eq!(parsed.document_id, doc.document_id);
        assert_eq!(parsed.subject_id, doc.subject_id);
        assert!((parsed.sample_rate_hz - 500.0).abs() < 1e-6);
        assert_eq!(parsed.leads, doc.leads);
        assert_eq!(parsed.annotations, doc.annotations);
    }

    #[test]
    fn rejects_invalid_xml_and_empty_leads() {
        assert!(parse_hl7_aecg("<not_aecg/>").is_err());
        let bad = Hl7AecgDocument {
            document_id: "id".to_string(),
            subject_id: "s".to_string(),
            effective_time_low: "0".to_string(),
            effective_time_high: "1".to_string(),
            sample_rate_hz: 250.0,
            leads: vec![],
            annotations: vec![],
        };
        assert!(write_hl7_aecg(&bad).is_err());
    }
}
