# biosignal-kit

Pure-Rust, zero-dependency biomedical signal processing library for ECG, PPG, EEG, EDA, EMG, respiration, sleep, and IMU analysis.

## Design Principles

- **Zero runtime dependencies**: compiles offline in pure `std` Rust with deterministic PRNGs for reproducible tests.
- **Clinical & DSP rigor**: zero-phase `filtfilt` filtering, linear-phase windowed-sinc FIR filters, Welford numerically stable variance, Pan-Tompkins QRS enhancement, Task Force (1996) HRV metrics, and AASM hypnogram analysis.
- **Verified modular architecture**: every module is self-contained and covered by deterministic unit and end-to-end integration tests via `cargo test`.

## Modules Implemented

- `error`: unified `BiosignalError` enum and `Result<T>` alias
- `signal` & `multichannel`: validated single-channel `Signal` and synchronized `MultiChannelSignal` with channel selection, CAR, reference, and bipolar derivations
- `stats`, `normalize` & `features`: descriptive/robust statistics, scaling, ZCR, line length, TKEO, and Higuchi fractal dimension
- `synth`: deterministic `DeterministicRng`, sine wave, Gaussian noise, baseline wander, PQRST ECG, and arterial PPG generators
- `window`, `spectral` & `wavelet`: taper windows, radix-2 FFT/IFFT, Welch PSD, Lomb-Scargle, STFT spectrogram, cross-correlation/lag, Hilbert analytic signal, and Haar/db4 wavelet denoising
- `filter`: moving average, EMA, DC blocker, RBJ `Biquad`, cascaded SOS Butterworth, windowed-sinc `FirFilter`, `filtfilt`, Savitzky-Golay, median/Hampel, and adaptive NLMS powerline cancellation
- `ecg` & `hrv`: Pan-Tompkins, R-peak detection, RR cleaning, QTc, ECG SQI, J+60ms ST morphology, and time/frequency/geometric/nonlinear HRV suites
- `ppg`, `eeg`, `sleep`, `eda`, `emg`, `resp` & `imu`: pulse wave hemodynamics, EEG bandpower/Hjorth/spindles/coherence/PLV, AASM hypnogram metrics, EDA SCR, EMG fatigue, respiration, and triaxial IMU step/ENMO analysis
- `resample`, `streaming` & `io`: linear/cubic resamplers, `RingBuffer`, Welford online stats, and zero-dependency CSV / EDF readers and writers

## Quick Start

```bash
cargo test
```
