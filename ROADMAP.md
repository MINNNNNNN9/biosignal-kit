# biosignal-kit — Architecture & Module Roadmap

`biosignal-kit` is a pure-Rust, zero-dependency biomedical signal processing library designed for deterministic offline analysis.

## Completed (Core Foundation)
- [x] Core crate bootstrap, `BiosignalError`, `Signal`
- [x] Descriptive & robust statistics (`mean`, `variance`, `std_dev`, `rms`, `peak_to_peak`, `percentile`, `median`, `iqr`, `mad`)
- [x] Signal normalization (`z_score`, `min_max_scale`, `robust_z_score`, `remove_mean`)
- [x] Deterministic synthetic generators (PRNG, sine, Gaussian noise, baseline wander, PQRST ECG, arterial PPG)
- [x] Digital filters (`moving_average`, `EMA`, `dc_blocker`, RBJ `Biquad` LP/HP/BP/Notch, zero-phase `filtfilt`)
- [x] ECG Pan-Tompkins pipeline, adaptive R-peak detector, RR extraction
- [x] Time-domain HRV (`SDNN`, `RMSSD`, `SDSD`, `pNN50`, `pNN20`, `mean_hr_bpm`) + end-to-end integration test

## Planned Module Breakdown
1. **Windowing & Spectral Analysis**: Hann, Hamming, Blackman, and Bartlett windows; radix-2 FFT / IFFT; periodogram; Welch PSD; Lomb-Scargle periodogram; STFT spectrogram; bandpower integration; cross-correlation & Hilbert analytic signal.
2. **Advanced Digital Filters**: Cascaded SOS Butterworth, windowed-sinc linear-phase FIR, Savitzky-Golay smoothing, median & Hampel outlier filters, Haar/db4 wavelet DWT/IDWT denoising, adaptive LMS/NLMS powerline canceller.
3. **ECG & HRV Analytics**: RR artifact cleaning, QTc correction formulas, ECG SQI, PR/ST morphology, frequency-domain HRV, geometric HRV, Poincaré, ApEn/SampEn, and DFA.
4. **PPG, EEG, Sleep & Multimodal**: PPG systolic/foot/PTT/SpO2, EEG bandpower/Hjorth/spindles/coherence/PLV, AASM hypnogram metrics, EDA, EMG, respiration, and triaxial IMU.
5. **Resampling, Streaming & I/O**: Linear/cubic resamplers, RingBuffer, online Welford statistics, multi-channel CAR, CSV, and EDF readers/writers.
