# biosignal-kit — Architecture & Module Roadmap

`biosignal-kit` is a pure-Rust, zero-dependency biomedical signal processing library designed for deterministic offline analysis across cardiovascular, neurological, respiratory, electrodermal, muscular, and wearable motion signals.

## Implemented Modules

- [x] **Core & Signal Representation**: `BiosignalError`, validated `Signal`, `MultiChannelSignal` (channel selection, Common Average Reference, reference & bipolar derivations)
- [x] **Statistics, Normalization & Features**: descriptive & robust statistics (`mean`, `variance`, `std_dev`, `rms`, `median`, `percentile`, `iqr`, `mad`), normalization (`z_score`, `min_max_scale`, `robust_z_score`, `remove_mean`), nonlinear/morphological features (`zero_crossing_rate`, `line_length`, `tkeo`, `higuchi_fractal_dimension`)
- [x] **Synthetic Waveform Generators**: deterministic PRNG, sine waves, Gaussian noise, baseline wander, 5-Gaussian PQRST ECG, arterial PPG
- [x] **Digital Filters & Wavelets**: moving average, EMA, DC blocker, RBJ `Biquad` (LP/HP/BP/Notch), cascaded SOS Butterworth, windowed-sinc linear-phase `FirFilter` (LP/HP/BP) & convolution, zero-phase `filtfilt`, Savitzky-Golay smoothing, median & Hampel spike filters, adaptive LMS/NLMS powerline canceller, Haar & Daubechies-4 (`db4`) DWT/IDWT and VisuShrink denoising
- [x] **Spectral & Time-Frequency Analysis**: window functions (Hann, Hamming, Blackman, Bartlett), radix-2 `Complex64` FFT/IFFT, periodogram & Welch PSD, Lomb-Scargle periodogram, STFT spectrogram, trapezoidal bandpower, cross-correlation / autocorrelation / lag estimation, FFT Hilbert analytic signal, envelope, phase & instantaneous frequency
- [x] **ECG & HRV Analytics**: Pan-Tompkins QRS enhancement, adaptive R-peak detector, Malik RR artifact cleaner, QTc formulas (Bazett, Fridericia, Framingham, Hodges), ECG Signal Quality Index (`kSQI`, `pSQI`, `basSQI`), PR isoelectric baseline & J+60ms ST-segment deviation; time-domain, frequency-domain, geometric (HTI, TINN), Poincaré (`SD1`, `SD2`, `CSI`, `CVI`), entropy (`ApEn`, `SampEn`), and DFA (`alpha1`, `alpha2`) HRV metrics
- [x] **PPG, EEG, Sleep & Multimodal Analyzers**: PPG systolic peak/foot detection, pulse transit time (PTT), SpO2 R-ratio; EEG canonical bandpowers, Hjorth parameters, spectral entropy & SEF95, N2 sleep spindle detector, cross-channel coherence & Phase Locking Value (PLV); AASM hypnogram architecture (`SE`, `WASO`, `SOL`, REM/NREM ratios); tonic/phasic EDA & SCR peaks; EMG envelope & fatigue (`MDF`, `MNF`); respiration rate & I:E ratio; triaxial IMU (`VM`, `ENMO`, step detection, activity intensity)
- [x] **Resampling, Streaming & I/O**: linear & cubic Catmull-Rom resamplers, fixed-capacity `RingBuffer`, online Welford running statistics, zero-dependency CSV and EDF binary readers/writers

## Upcoming Engineering Milestones

1. **Linear Algebra & Blind Source Separation**: lightweight symmetric eigensolver / Cholesky core, multi-channel PCA whitening, and FastICA for EOG/EMG artifact separation.
2. **Advanced Sleep & Neurological Events**: K-complex detection, cross-frequency phase-amplitude coupling (PAC), and automated artifact scoring.
3. **Extended Cardiovascular & Respiratory Analytics**: P/Q/S/T fiducial delineation, PPG signal quality index (skewness, template correlation, perfusion index), and apnea/hypopnea event detection (AHI).
4. **File Formats & Tooling**: PhysioNet WFDB `.hea` / `.dat` (format 16 / 212) parser and writer, EDF+ annotations, and reproducible benchmark suites.
