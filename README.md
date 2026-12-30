# biosignal-kit

Pure-Rust, zero-dependency biomedical signal processing library for ECG, PPG, and HRV analysis.

## Design Principles

- **Zero runtime dependencies**: compiles offline in pure `std` Rust with deterministic PRNGs for reproducible tests.
- **Clinical & DSP rigor**: zero-phase `filtfilt` filtering, Welford numerically stable variance, Pan-Tompkins QRS enhancement, and Task Force (1996) HRV metrics.
- **Verified modular architecture**: every module is self-contained and covered by deterministic unit and integration tests via `cargo test`.

## Modules Implemented

- `error`: unified `BiosignalError` enum and `Result<T>` alias
- `signal`: validated single-channel `Signal` struct with metadata and time-based slicing
- `stats`: descriptive (`mean`, `variance`, `std_dev`, `rms`, `peak_to_peak`) and robust (`median`, `percentile`, `iqr`, `mad`) statistics
- `normalize`: `z_score`, `min_max_scale`, `robust_z_score`, `remove_mean`
- `synth`: deterministic `DeterministicRng`, `sine_wave`, `gaussian_noise`, `baseline_wander`, `ecg::generate_ecg` (5-Gaussian PQRST), `ppg::generate_ppg`
- `filter`: `moving_average`, `exponential_moving_average`, `dc_blocker`, `Biquad` (lowpass, highpass, bandpass, 50/60 Hz notch), and zero-phase `filtfilt`
- `ecg`: Pan-Tompkins preprocessing (`derivative_5pt`, `pan_tompkins_energy`), adaptive `detect_r_peaks`, and `rr_intervals_ms`
- `hrv`: Task Force time-domain metrics (`SDNN`, `RMSSD`, `SDSD`, `NN50`, `pNN50`, `NN20`, `pNN20`, `mean_hr_bpm`)

## Quick Start

```bash
cargo test
```
