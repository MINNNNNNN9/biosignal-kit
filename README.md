# biosignal-kit

Pure-Rust, zero-dependency biomedical signal processing library for ECG, PPG, EEG, EOG, EDA, EMG, respiration, sleep, and IMU analysis.

## Design Principles

- **Zero runtime dependencies**: compiles offline in pure `std` Rust with deterministic PRNGs for reproducible tests.
- **Clinical & DSP rigor**: zero-phase `filtfilt` filtering, Butterworth/Chebyshev/Bessel SOS cascades, linear-phase windowed-sinc FIR filters, Pan-Tompkins QRS enhancement, Task Force (1996) & nonlinear HRV metrics, and AASM sleep analysis.
- **Verified modular architecture**: every module is self-contained and covered by deterministic unit and end-to-end integration tests via `cargo test`.

## Modules Implemented

- `error`, `signal` & `linalg`: unified `BiosignalError`, validated `Signal`, symmetric eigensolver & Cholesky/QR linear algebra core
- `multichannel`: synchronized `MultiChannelSignal`, CAR/bipolar derivations, PCA whitening, FastICA, Common Spatial Patterns (CSP), Surface Laplacian, pairwise Granger causality, and MVAR Partial Directed Coherence (PDC) / Directed Transfer Function (DTF)
- `stats`, `normalize` & `features`: descriptive/robust statistics, scaling, ZCR, line length, TKEO, and Higuchi fractal dimension
- `synth`: deterministic `DeterministicRng`, sine wave, Gaussian noise, baseline wander, PQRST ECG, and arterial PPG generators
- `window`, `spectral` & `wavelet`: taper windows, radix-2 FFT/IFFT, Welch PSD, Burg AR PSD, Lomb-Scargle, STFT/ISTFT, Morlet CWT, EMD, Haar/db4 DWT/IDWT & WPD, Bispectrum/Bicoherence, cross-correlation/lag, and Hilbert analytic signal
- `filter`: moving average, EMA, DC blocker, RBJ `Biquad`, Butterworth/Chebyshev Type I & II/Bessel/Elliptic (Cauer) SOS cascades, harmonic powerline notch bank, windowed-sinc & Parks-McClellan (Remez) equiripple `FirFilter`, `filtfilt`, Savitzky-Golay, median/Hampel, NLMS & RLS adaptive cancellers, and 1D/multi-state Kalman filters
- `ecg` & `hrv`: Pan-Tompkins, R-peak detection, RR cleaning, QTc, ECG SQI, P/Q/S/T delineation, multi-lead QT/QTc/JT dispersion, J+60ms ST morphology, arrhythmia/AF screening, Heart Rate Turbulence (TO/TS), ECG-Derived Respiration (EDR), MMA T-Wave Alternans (TWA), Dower VCG & QRS electrical axis, fetal/maternal ECG separation; time/frequency/geometric/Poincaré/entropy/DFA/MSE/RQA HRV suites
- `ppg`, `eeg`, `eog`, `sleep`, `eda`, `emg`, `resp` & `imu`: PPG morphology/APG/SQI/arterial stiffness (SI, RI, AIx, IPA)/PTT blood pressure/SpO2 & ODI3/ODI4; EEG bandpower, FAA, ASR, Riemannian geometry & LDA/MDM BCI classifiers, Hjorth, ERP, spindles, K-complexes, Slow Oscillations & SO–Spindle coupling, PAC, microstates, coherence/PLV; EOG blink/saccade & ocular regression; AASM hypnogram & rule-based EEG sleep staging; EDA tonic/phasic SCR; EMG onset/fatigue/MVC & Co-Contraction Index (CCI); respiration, apnea/hypopnea, RSA & Baroreflex Sensitivity (BRS); triaxial IMU VM/ENMO/steps & 6-DOF Madgwick AHRS orientation
- `resample`, `streaming` & `io`: linear/cubic and anti-aliasing polyphase multirate resamplers, `RingBuffer`, Welford online stats, real-time R-peak & sliding-window HRV trackers, zero-dependency CSV, EDF/EDF+ TAL, 24-bit BioSemi BDF, and PhysioNet WFDB (`.hea`/`.dat`/`.atr`) readers/writers, plus automated MIT-BIH (AAMI EC57) validation harness

## Quick Start

```bash
cargo test
cargo run --example ecg_hrv_pipeline
cargo run --release --example benchmark_suite
```
