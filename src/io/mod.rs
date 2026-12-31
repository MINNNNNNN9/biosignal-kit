//! Zero-dependency biomedical signal I/O formats (CSV and EDF).

pub mod csv;
pub mod edf;

pub use csv::{parse_csv, write_signals_csv, CsvTable};
pub use edf::{parse_edf, write_edf, EdfFile, EdfHeader, EdfSignalHeader, EdfWriteMeta};
