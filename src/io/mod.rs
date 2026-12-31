//! Zero-dependency biomedical signal I/O formats (CSV, EDF, and PhysioNet WFDB).

pub mod csv;
pub mod edf;
pub mod wfdb;

pub use csv::{parse_csv, write_signals_csv, CsvTable};
pub use edf::{parse_edf, write_edf, EdfFile, EdfHeader, EdfSignalHeader, EdfWriteMeta};
pub use wfdb::{
    parse_wfdb_header, parse_wfdb_signals, write_wfdb_header, write_wfdb_signals, WfdbFormat,
    WfdbHeader, WfdbRecord, WfdbSignalSpec,
};
