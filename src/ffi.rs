//! Zero-dependency C-ABI (`extern "C"`) interoperability bindings for cross-language
//! deployment (C, C++, Python `ctypes`, Swift, and C# / Unity P/Invoke).
//!
//! Every exported function catches invalid pointers/parameters and returns a deterministic
//! [`BiosignalStatus`] code without panicking across the FFI boundary.

use std::slice;

use crate::ecg::detect_r_peaks;
use crate::error::BiosignalError;
use crate::filter::SosCascade;
use crate::hrv::time_domain::compute_time_domain_hrv;
use crate::streaming::{StreamingRPeakConfig, StreamingRPeakDetector};

/// C-compatible status code returned by `biosignal-kit` FFI functions.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BiosignalStatus {
    /// Operation succeeded.
    Ok = 0,
    /// A required pointer argument was null.
    NullPointer = 1,
    /// One or more scalar parameters were out of range.
    InvalidParameter = 2,
    /// Input buffer had too few samples (or output capacity was insufficient).
    InsufficientSamples = 3,
    /// Input buffer contained `NaN` or `±inf`.
    NonFiniteSample = 4,
    /// Input/output lengths did not match or another error occurred.
    LengthMismatch = 5,
}

impl From<BiosignalError> for BiosignalStatus {
    fn from(err: BiosignalError) -> Self {
        match err {
            BiosignalError::EmptySignal | BiosignalError::InsufficientSamples { .. } => {
                Self::InsufficientSamples
            }
            BiosignalError::InvalidSampleRate(_) | BiosignalError::InvalidParameter { .. } => {
                Self::InvalidParameter
            }
            BiosignalError::NonFiniteSample { .. } => Self::NonFiniteSample,
            BiosignalError::LengthMismatch { .. } => Self::LengthMismatch,
        }
    }
}

/// Applies a zero-phase even-order Butterworth low-pass SOS filter (`filtfilt`) from `input`
/// into `output` (both of length `len`).
///
/// # Safety
/// - `input` must point to at least `len` valid `f64` elements.
/// - `output` must point to writable memory for at least `len` `f64` elements (non-overlapping with `input`).
#[no_mangle]
pub unsafe extern "C" fn biosignal_butterworth_lowpass_filtfilt(
    input: *const f64,
    len: usize,
    sample_rate: f64,
    cutoff_hz: f64,
    order: usize,
    output: *mut f64,
) -> BiosignalStatus {
    if input.is_null() || output.is_null() {
        return BiosignalStatus::NullPointer;
    }
    if len == 0 {
        return BiosignalStatus::InsufficientSamples;
    }
    let inp = unsafe { slice::from_raw_parts(input, len) };
    let out = unsafe { slice::from_raw_parts_mut(output, len) };

    let filter = match SosCascade::butterworth_lowpass(sample_rate, cutoff_hz, order) {
        Ok(f) => f,
        Err(e) => return e.into(),
    };
    match filter.filtfilt(inp) {
        Ok(y) => {
            out.copy_from_slice(&y);
            BiosignalStatus::Ok
        }
        Err(e) => e.into(),
    }
}

/// Applies a zero-phase Butterworth band-pass SOS filter (`filtfilt`) from `input` into `output`.
///
/// # Safety
/// - `input` must point to at least `len` valid `f64` elements.
/// - `output` must point to writable memory for at least `len` `f64` elements.
#[no_mangle]
pub unsafe extern "C" fn biosignal_butterworth_bandpass_filtfilt(
    input: *const f64,
    len: usize,
    sample_rate: f64,
    low_hz: f64,
    high_hz: f64,
    order_per_edge: usize,
    output: *mut f64,
) -> BiosignalStatus {
    if input.is_null() || output.is_null() {
        return BiosignalStatus::NullPointer;
    }
    if len == 0 {
        return BiosignalStatus::InsufficientSamples;
    }
    let inp = unsafe { slice::from_raw_parts(input, len) };
    let out = unsafe { slice::from_raw_parts_mut(output, len) };

    let filter =
        match SosCascade::butterworth_bandpass(sample_rate, low_hz, high_hz, order_per_edge) {
            Ok(f) => f,
            Err(e) => return e.into(),
        };
    match filter.filtfilt(inp) {
        Ok(y) => {
            out.copy_from_slice(&y);
            BiosignalStatus::Ok
        }
        Err(e) => e.into(),
    }
}

/// Detects ECG R-peaks in `input[0..len]` and writes up to `max_peaks` sample indices into
/// `out_peaks`, storing the total number of detected peaks in `*out_count`.
///
/// # Safety
/// - `input` must point to `len` valid `f64` elements.
/// - `out_peaks` must point to writable space for `max_peaks` `usize` elements (when `max_peaks > 0`).
/// - `out_count` must be a valid non-null writable pointer.
#[no_mangle]
pub unsafe extern "C" fn biosignal_detect_r_peaks(
    input: *const f64,
    len: usize,
    sample_rate: f64,
    out_peaks: *mut usize,
    max_peaks: usize,
    out_count: *mut usize,
) -> BiosignalStatus {
    if input.is_null() || out_count.is_null() || (max_peaks > 0 && out_peaks.is_null()) {
        return BiosignalStatus::NullPointer;
    }
    if len == 0 {
        return BiosignalStatus::InsufficientSamples;
    }
    let inp = unsafe { slice::from_raw_parts(input, len) };
    match detect_r_peaks(inp, sample_rate) {
        Ok(peaks) => {
            let n = peaks.len();
            unsafe {
                *out_count = n;
            }
            if n > max_peaks {
                if max_peaks > 0 {
                    let dst = unsafe { slice::from_raw_parts_mut(out_peaks, max_peaks) };
                    dst.copy_from_slice(&peaks[..max_peaks]);
                }
                return BiosignalStatus::InsufficientSamples;
            }
            if n > 0 {
                let dst = unsafe { slice::from_raw_parts_mut(out_peaks, n) };
                dst.copy_from_slice(&peaks);
            }
            BiosignalStatus::Ok
        }
        Err(e) => e.into(),
    }
}

/// Computes time-domain HRV metrics (`SDNN`, `RMSSD`, `pNN50`, `mean_hr_bpm`) from RR intervals (ms).
///
/// # Safety
/// - `rr_ms` must point to `len` valid `f64` elements.
/// - Output pointers may be null if that metric is not needed.
#[no_mangle]
pub unsafe extern "C" fn biosignal_hrv_time_metrics(
    rr_ms: *const f64,
    len: usize,
    out_sdnn: *mut f64,
    out_rmssd: *mut f64,
    out_pnn50: *mut f64,
    out_mean_hr_bpm: *mut f64,
) -> BiosignalStatus {
    if rr_ms.is_null() {
        return BiosignalStatus::NullPointer;
    }
    if len == 0 {
        return BiosignalStatus::InsufficientSamples;
    }
    let rr = unsafe { slice::from_raw_parts(rr_ms, len) };
    match compute_time_domain_hrv(rr) {
        Ok(m) => {
            unsafe {
                if !out_sdnn.is_null() {
                    *out_sdnn = m.sdnn_ms;
                }
                if !out_rmssd.is_null() {
                    *out_rmssd = m.rmssd_ms;
                }
                if !out_pnn50.is_null() {
                    *out_pnn50 = m.pnn50_pct;
                }
                if !out_mean_hr_bpm.is_null() {
                    *out_mean_hr_bpm = m.mean_hr_bpm;
                }
            }
            BiosignalStatus::Ok
        }
        Err(e) => e.into(),
    }
}

/// Opaque handle for a real-time sample-by-sample ECG R-peak detector.
pub struct BiosignalStreamingRPeakHandle {
    inner: StreamingRPeakDetector,
}

/// Allocates a new real-time [`StreamingRPeakDetector`] handle for `sample_rate` Hz.
/// Returns null if `sample_rate` is invalid.
#[no_mangle]
pub extern "C" fn biosignal_streaming_rpeak_create(
    sample_rate: f64,
) -> *mut BiosignalStreamingRPeakHandle {
    match StreamingRPeakDetector::new(sample_rate, StreamingRPeakConfig::default()) {
        Ok(inner) => Box::into_raw(Box::new(BiosignalStreamingRPeakHandle { inner })),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Feeds a single ECG sample into a streaming R-peak detector handle.
///
/// Sets `*out_is_peak = 1` and `*out_peak_index = idx` when a beat is emitted, else `*out_is_peak = 0`.
///
/// # Safety
/// - `handle` must be a valid pointer returned by [`biosignal_streaming_rpeak_create`].
/// - `out_is_peak` and `out_peak_index` must be valid non-null writable pointers.
#[no_mangle]
pub unsafe extern "C" fn biosignal_streaming_rpeak_push(
    handle: *mut BiosignalStreamingRPeakHandle,
    sample: f64,
    out_is_peak: *mut u8,
    out_peak_index: *mut usize,
) -> BiosignalStatus {
    if handle.is_null() || out_is_peak.is_null() || out_peak_index.is_null() {
        return BiosignalStatus::NullPointer;
    }
    let det = unsafe { &mut (*handle).inner };
    match det.push_sample(sample) {
        Ok(Some(ev)) => {
            unsafe {
                *out_is_peak = 1;
                *out_peak_index = ev.sample_index;
            }
            BiosignalStatus::Ok
        }
        Ok(None) => {
            unsafe {
                *out_is_peak = 0;
            }
            BiosignalStatus::Ok
        }
        Err(e) => e.into(),
    }
}

/// Frees a [`BiosignalStreamingRPeakHandle`] previously created by [`biosignal_streaming_rpeak_create`].
///
/// # Safety
/// - `handle` must either be null or a pointer returned by [`biosignal_streaming_rpeak_create`]
///   that has not already been freed.
#[no_mangle]
pub unsafe extern "C" fn biosignal_streaming_rpeak_free(
    handle: *mut BiosignalStreamingRPeakHandle,
) {
    if !handle.is_null() {
        unsafe {
            drop(Box::from_raw(handle));
        }
    }
}

/// Returns a self-contained C99 header (`biosignal_kit.h`) declaring all exported FFI symbols.
pub fn c_header_string() -> &'static str {
    r#"#ifndef BIOSIGNAL_KIT_H
#define BIOSIGNAL_KIT_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    BIOSIGNAL_OK = 0,
    BIOSIGNAL_NULL_POINTER = 1,
    BIOSIGNAL_INVALID_PARAMETER = 2,
    BIOSIGNAL_INSUFFICIENT_SAMPLES = 3,
    BIOSIGNAL_NON_FINITE_SAMPLE = 4,
    BIOSIGNAL_LENGTH_MISMATCH = 5
} BiosignalStatus;

typedef struct BiosignalStreamingRPeakHandle BiosignalStreamingRPeakHandle;

BiosignalStatus biosignal_butterworth_lowpass_filtfilt(
    const double *input, size_t len, double sample_rate,
    double cutoff_hz, size_t order, double *output);

BiosignalStatus biosignal_butterworth_bandpass_filtfilt(
    const double *input, size_t len, double sample_rate,
    double low_hz, double high_hz, size_t order_per_edge, double *output);

BiosignalStatus biosignal_detect_r_peaks(
    const double *input, size_t len, double sample_rate,
    size_t *out_peaks, size_t max_peaks, size_t *out_count);

BiosignalStatus biosignal_hrv_time_metrics(
    const double *rr_ms, size_t len,
    double *out_sdnn, double *out_rmssd, double *out_pnn50, double *out_mean_hr_bpm);

BiosignalStreamingRPeakHandle *biosignal_streaming_rpeak_create(double sample_rate);
BiosignalStatus biosignal_streaming_rpeak_push(
    BiosignalStreamingRPeakHandle *handle, double sample,
    uint8_t *out_is_peak, size_t *out_peak_index);
void biosignal_streaming_rpeak_free(BiosignalStreamingRPeakHandle *handle);

#ifdef __cplusplus
}
#endif

#endif /* BIOSIGNAL_KIT_H */
"#
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::ecg::{generate_ecg, EcgConfig};

    #[test]
    fn ffi_filter_rpeak_hrv_and_streaming_handle_roundtrip() {
        let synth = generate_ecg(&EcgConfig {
            heart_rate_bpm: 72.0,
            duration_secs: 10.0,
            sample_rate: 250.0,
            noise_std: 0.01,
            baseline_wander_amp: 0.05,
            powerline_interference: None,
            seed: 42,
        })
        .unwrap();
        let x = synth.signal.samples();
        let mut filtered = vec![0.0; x.len()];

        unsafe {
            let st = biosignal_butterworth_bandpass_filtfilt(
                x.as_ptr(),
                x.len(),
                250.0,
                0.5,
                40.0,
                2,
                filtered.as_mut_ptr(),
            );
            assert_eq!(st, BiosignalStatus::Ok);

            let mut peaks = vec![0usize; 64];
            let mut count = 0usize;
            let st_pk = biosignal_detect_r_peaks(
                filtered.as_ptr(),
                filtered.len(),
                250.0,
                peaks.as_mut_ptr(),
                peaks.len(),
                &mut count,
            );
            assert_eq!(st_pk, BiosignalStatus::Ok);
            assert!(count >= 10);

            let rrs: Vec<f64> = peaks[..count]
                .windows(2)
                .map(|w| (w[1] - w[0]) as f64 * 1000.0 / 250.0)
                .collect();
            let (mut sdnn, mut rmssd, mut pnn50, mut hr) = (0.0, 0.0, 0.0, 0.0);
            let st_hrv = biosignal_hrv_time_metrics(
                rrs.as_ptr(),
                rrs.len(),
                &mut sdnn,
                &mut rmssd,
                &mut pnn50,
                &mut hr,
            );
            assert_eq!(st_hrv, BiosignalStatus::Ok);
            assert!((hr - 72.0).abs() < 3.0);

            // Streaming opaque handle
            let handle = biosignal_streaming_rpeak_create(250.0);
            assert!(!handle.is_null());
            let mut stream_peaks = 0usize;
            for &s in x {
                let mut is_pk = 0u8;
                let mut pk_idx = 0usize;
                assert_eq!(
                    biosignal_streaming_rpeak_push(handle, s, &mut is_pk, &mut pk_idx),
                    BiosignalStatus::Ok
                );
                if is_pk != 0 {
                    stream_peaks += 1;
                }
            }
            biosignal_streaming_rpeak_free(handle);
            assert!(stream_peaks >= 8);
        }

        assert!(c_header_string().contains("biosignal_detect_r_peaks"));
    }

    #[test]
    fn ffi_rejects_null_pointers_safely() {
        unsafe {
            assert_eq!(
                biosignal_butterworth_lowpass_filtfilt(
                    std::ptr::null(),
                    10,
                    100.0,
                    10.0,
                    2,
                    std::ptr::null_mut(),
                ),
                BiosignalStatus::NullPointer
            );
            assert!(biosignal_streaming_rpeak_create(0.0).is_null());
        }
    }
}
