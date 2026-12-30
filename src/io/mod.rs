//! Zero-dependency biomedical signal I/O formats (CSV and EDF).

pub mod csv;

pub use csv::{parse_csv, write_signals_csv, CsvTable};
