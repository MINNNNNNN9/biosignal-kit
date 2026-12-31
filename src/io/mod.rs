//! Zero-dependency biomedical signal I/O formats (CSV, EDF/EDF+C & TAL, 24-bit BDF, HL7 aECG XML, and PhysioNet WFDB).

pub mod bdf;
pub mod csv;
pub mod edf;
pub mod edf_plus;
pub mod edf_plus_file;
pub mod hl7_aecg;
pub mod wfdb;

pub use bdf::{parse_bdf, write_bdf, BdfFile, BdfHeader, BdfSignalHeader, BdfWriteMeta};
pub use csv::{parse_csv, write_signals_csv, CsvTable};
pub use edf::{parse_edf, write_edf, EdfFile, EdfHeader, EdfSignalHeader, EdfWriteMeta};
pub use edf_plus::{parse_edf_plus_tals, write_edf_plus_tals, EdfAnnotation, TalRecord};
pub use edf_plus_file::{parse_edf_plus, write_edf_plus, EdfPlusFile};
pub use hl7_aecg::{parse_hl7_aecg, write_hl7_aecg, Hl7AecgDocument, Hl7Annotation, Hl7Lead};
pub use wfdb::{
    parse_wfdb_header, parse_wfdb_signals, write_wfdb_header, write_wfdb_signals, WfdbFormat,
    WfdbHeader, WfdbRecord, WfdbSignalSpec,
};
