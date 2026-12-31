//! Zero-dependency CSV reader and writer for multi-channel uniformly sampled biomedical signals.

use std::fmt::Write as _;

use crate::error::{BiosignalError, Result};
use crate::signal::{validate_finite, validate_sample_rate, Signal};

/// Parsed numeric CSV table stored in column-major layout.
#[derive(Debug, Clone, PartialEq)]
pub struct CsvTable {
    /// Column header names (synthesized as `col_0`, `col_1`, ... when `has_header == false`).
    pub headers: Vec<String>,
    /// Column-major finite sample vectors (`columns[col][row]`).
    pub columns: Vec<Vec<f64>>,
}

impl CsvTable {
    /// Returns the number of columns.
    pub fn num_cols(&self) -> usize {
        self.columns.len()
    }

    /// Returns the number of data rows.
    pub fn num_rows(&self) -> usize {
        self.columns.first().map_or(0, Vec::len)
    }

    /// Extracts column `col_idx` as a [`Signal`] at the given `sample_rate` (Hz).
    pub fn to_signal(&self, col_idx: usize, sample_rate: f64) -> Result<Signal> {
        validate_sample_rate(sample_rate)?;
        let col = self.columns.get(col_idx).ok_or(BiosignalError::InvalidParameter {
            name: "col_idx",
            reason: "column index out of bounds",
        })?;
        let mut sig = Signal::new(col.clone(), sample_rate)?;
        if let Some(name) = self.headers.get(col_idx) {
            if !name.is_empty() {
                sig = sig.with_label(name.clone());
            }
        }
        Ok(sig)
    }

    /// Finds the index of a column by exact header name.
    pub fn column_index(&self, name: &str) -> Option<usize> {
        self.headers.iter().position(|h| h == name)
    }
}

/// Parses a comma-separated numeric text table into a [`CsvTable`].
///
/// Blank lines and lines starting with `#` are ignored. All rows must have the same number
/// of columns and contain finite floating-point numbers.
pub fn parse_csv(text: &str, has_header: bool) -> Result<CsvTable> {
    let mut lines = text
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'));

    let first_line = lines.next().ok_or(BiosignalError::EmptySignal)?;
    let (headers, first_data_line): (Vec<String>, Option<&str>) = if has_header {
        let hdrs = first_line
            .split(',')
            .map(|s| s.trim().trim_matches('"').to_string())
            .collect();
        (hdrs, None)
    } else {
        let n_cols = first_line.split(',').count();
        let hdrs = (0..n_cols).map(|i| format!("col_{i}")).collect();
        (hdrs, Some(first_line))
    };

    let n_cols = headers.len();
    if n_cols == 0 {
        return Err(BiosignalError::EmptySignal);
    }

    let mut columns: Vec<Vec<f64>> = vec![Vec::new(); n_cols];
    let mut row_count = 0usize;

    let mut parse_row = |line: &str| -> Result<()> {
        let parts: Vec<&str> = line.split(',').collect();
        if parts.len() != n_cols {
            return Err(BiosignalError::LengthMismatch {
                expected: n_cols,
                actual: parts.len(),
            });
        }
        for (c, raw) in parts.iter().enumerate() {
            let val: f64 = raw.trim().parse().map_err(|_| BiosignalError::InvalidParameter {
                name: "csv",
                reason: "failed to parse floating-point cell",
            })?;
            if !val.is_finite() {
                return Err(BiosignalError::NonFiniteSample { index: row_count });
            }
            columns[c].push(val);
        }
        row_count += 1;
        Ok(())
    };

    if let Some(row) = first_data_line {
        parse_row(row)?;
    }
    for line in lines {
        parse_row(line)?;
    }

    if row_count == 0 {
        return Err(BiosignalError::EmptySignal);
    }

    Ok(CsvTable { headers, columns })
}

/// Serializes one or more equal-length synchronized [`Signal`]s into a CSV string.
///
/// When `include_time_col` is `true`, prepends a `time_s` column computed from the
/// first signal's sampling rate.
pub fn write_signals_csv(signals: &[&Signal], include_time_col: bool) -> Result<String> {
    if signals.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    let expected_len = signals[0].len();
    let expected_fs = signals[0].sample_rate();
    if expected_len == 0 {
        return Err(BiosignalError::EmptySignal);
    }

    for sig in signals {
        if sig.len() != expected_len {
            return Err(BiosignalError::LengthMismatch {
                expected: expected_len,
                actual: sig.len(),
            });
        }
        if (sig.sample_rate() - expected_fs).abs() > 1e-9 {
            return Err(BiosignalError::InvalidParameter {
                name: "sample_rate",
                reason: "all signals must share the same sampling rate for CSV export",
            });
        }
        validate_finite(sig.samples())?;
    }

    let mut out = String::new();
    let mut header_parts: Vec<String> = Vec::with_capacity(signals.len() + usize::from(include_time_col));
    if include_time_col {
        header_parts.push("time_s".to_string());
    }
    for (idx, sig) in signals.iter().enumerate() {
        let name = sig
            .label()
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("ch_{idx}"));
        header_parts.push(name);
    }
    writeln!(&mut out, "{}", header_parts.join(",")).unwrap();

    for i in 0..expected_len {
        let mut first = true;
        if include_time_col {
            write!(&mut out, "{:.6}", i as f64 / expected_fs).unwrap();
            first = false;
        }
        for sig in signals {
            if !first {
                out.push(',');
            }
            write!(&mut out, "{:.6}", sig.samples()[i]).unwrap();
            first = false;
        }
        out.push('\n');
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrips_multi_channel_signals_via_csv() {
        let ecg = Signal::new(vec![0.1, 0.85, -0.2, 0.05], 250.0)
            .unwrap()
            .with_label("ECG_II");
        let ppg = Signal::new(vec![1.0, 1.2, 1.1, 0.9], 250.0)
            .unwrap()
            .with_label("PPG");

        let csv_text = write_signals_csv(&[&ecg, &ppg], true).unwrap();
        let table = parse_csv(&csv_text, true).unwrap();

        assert_eq!(table.headers, vec!["time_s", "ECG_II", "PPG"]);
        assert_eq!(table.num_rows(), 4);
        assert_eq!(table.column_index("PPG"), Some(2));

        let ecg_back = table.to_signal(1, 250.0).unwrap();
        assert_eq!(ecg_back.label(), Some("ECG_II"));
        for (a, b) in ecg.samples().iter().zip(ecg_back.samples().iter()) {
            assert!((a - b).abs() < 1e-6);
        }
    }

    #[test]
    fn parses_headerless_csv_with_comments_and_rejects_malformed() {
        let raw = "# biomedical recording\n1.0, 2.0\n\n3.5, 4.5\n";
        let table = parse_csv(raw, false).unwrap();
        assert_eq!(table.headers, vec!["col_0", "col_1"]);
        assert_eq!(table.columns[0], vec![1.0, 3.5]);
        assert_eq!(table.columns[1], vec![2.0, 4.5]);

        assert!(parse_csv("a,b\n1.0\n", true).is_err());
        assert!(parse_csv("a,b\n1.0,nan\n", true).is_err());
        assert!(parse_csv("a,b\n", true).is_err());
    }
}
