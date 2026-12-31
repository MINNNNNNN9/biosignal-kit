# biosignal-kit — Architecture & Module Roadmap

`biosignal-kit` is a pure-Rust, zero-dependency biomedical signal processing library designed for deterministic offline and streaming analysis across cardiovascular, neurological, ocular, respiratory, electrodermal, muscular, and wearable motion signals.

## Implemented Modules

- [x] **Core, Signal Representation & Linear Algebra**: `BiosignalError`, validated `Signal`, lightweight symmetric eigensolver / Cholesky / linear-system solver (`linalg`)
- [x] **Multichannel & Spatial Filtering**: `MultiChannelSignal` (channel selection, CAR, reference & bipolar derivations), PCA whitening, FastICA blind source separation, two-class BCI Common Spatial Patterns (CSP), Surface Laplacian, pairwise time-domain Granger causality, and MVAR Partial Directed Coherence (PDC)
- [x] **Statistics, Normalization & Features**: descriptive & robust statistics (`mean`, `variance`, `std_dev`, `rms`, `median`, `percentile`, `iqr`, `mad`), normalization (`z_score`, `min_max_scale`, `robust_z_score`, `remove_mean`), nonlinear/morphological features (`zero_crossing_rate`, `line_length`, `tkeo`, `higuchi_fractal_dimension`)
- [x] **Synthetic Waveform Generators**: deterministic PRNG, sine waves, Gaussian noise, baseline wander, 5-Gaussian PQRST ECG, arterial PPG
- [x] **Digital Filters & Wavelets**: moving average, EMA, DC blocker, RBJ `Biquad`, Butterworth / Chebyshev Type I & II / Bessel-Thomson SOS cascades, powerline harmonic notch bank, windowed-sinc `FirFilter`, zero-phase `filtfilt`, Savitzky-Golay, median & Hampel spike filters, adaptive NLMS & RLS cancellers, 1D/multi-state Kalman filters, Haar/db4 DWT/IDWT, VisuShrink denoising, and Wavelet Packet Decomposition (WPD)
- [x] **Spectral & Time-Frequency Analysis**: window functions, radix-2 `Complex64` FFT/IFFT, periodogram & Welch PSD, Burg AR parametric PSD, Lomb-Scargle, STFT/ISTFT spectrogram, Morlet CWT, Empirical Mode Decomposition (EMD), bandpower, cross-correlation/lag, and FFT Hilbert analytic signal
- [x] **ECG & HRV Analytics**: Pan-Tompkins QRS enhancement, adaptive R-peak detector, Malik RR artifact cleaner, QTc formulas, ECG SQI, P/Q/S/T fiducial delineation, J+60ms ST-segment deviation, RR arrhythmia/AF screening, Heart Rate Turbulence (TO/TS), ECG-Derived Respiration (EDR), MMA T-Wave Alternans (TWA), Dower VCG & frontal-plane QRS electrical axis; time-domain, frequency-domain, geometric (HTI, TINN), Poincaré (`SD1`, `SD2`, `CSI`, `CVI`), entropy (`ApEn`, `SampEn`, `MSE`), DFA (`alpha1`, `alpha2`), and Recurrence Quantification Analysis (`RQA`)
- [x] **PPG, EEG, EOG, Sleep & Multimodal Analyzers**: PPG systolic peak/foot/APG/SQI/arterial stiffness (`SI`, `RI`, `AIx`, `IPA`)/PTT blood pressure/SpO2; EEG bandpowers, Frontal Alpha Asymmetry (FAA), Hjorth, spectral entropy/SEF95, ERP epoching, N2 sleep spindles, K-complexes, cross-frequency PAC, GFP & microstates, coherence & PLV; EOG blink/saccade detection & OLS ocular artifact regression; AASM hypnogram & rule-based 30s EEG sleep staging; tonic/phasic EDA & SCR peaks; EMG envelope, TKEO onset/offset & fatigue; respiration rate, I:E ratio, apnea/hypopnea (AHI) & RSA; triaxial IMU (`VM`, `ENMO`, steps, activity intensity) & 6-DOF Madgwick AHRS orientation
- [x] **Resampling, Streaming & I/O**: linear & cubic Catmull-Rom resamplers, `RingBuffer`, online Welford & sliding-window stats, real-time sample-by-sample R-peak detector & sliding-window HRV tracker, and zero-dependency CSV, EDF, EDF+ TAL annotations, 24-bit BioSemi BDF, and PhysioNet WFDB readers/writers

## Upcoming Engineering Milestones

1. **Advanced Filter Design & Adaptive DSP**: Elliptic (Cauer) IIR filters, Remez/Parks-McClellan equiripple FIR design, and Variable Step-Size NLMS.
2. **Neurological & BCI Extensions**: Directed Transfer Function (DTF), Riemannian geometry tangent-space covariance features for BCI, and automated EEG Artifact Subspace Reconstruction (ASR).
3. **Cardiovascular & Multimodal Extensions**: Fetal/maternal ECG separation pipeline, multi-lead QT dispersion, and baroreflex sensitivity (BRS) sequence method.
4. **Tooling & Benchmarks**: Reproducible pure-Rust benchmark harness and `no_std` + `alloc` feature-gate support for embedded wearables.
