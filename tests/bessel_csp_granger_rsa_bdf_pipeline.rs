//! End-to-end integration pipelines exercising Bessel-Thomson filters,
//! harmonic notch banks, Wavelet Packet Decomposition, CSP, Surface Laplacian,
//! Granger causality, RSA cardiorespiratory coupling, cuffless PTT BP, and BioSemi BDF I/O.

use std::f64::consts::PI;

use biosignal_kit::filter::{BesselCascade, HarmonicNotchBank};
use biosignal_kit::io::{parse_bdf, write_bdf, BdfWriteMeta};
use biosignal_kit::linalg::Matrix;
use biosignal_kit::multichannel::{
    fit_csp, granger_causality, surface_laplacian_from_coords, MultiChannelSignal,
};
use biosignal_kit::ppg::{
    calibrate_ptt_bp, estimate_bp_from_ptt, BpCalibrationPoint, BpModelKind,
};
use biosignal_kit::resp::compute_rsa;
use biosignal_kit::signal::Signal;
use biosignal_kit::spectral::{wpd_decompose, wpd_reconstruct, WaveletFamily};
use biosignal_kit::synth::DeterministicRng;

#[test]
fn bessel_harmonic_notch_and_wpd_pipeline() {
    let fs = 500.0;
    let n = 1024;
    let clean: Vec<f64> = (0..n)
        .map(|i| {
            let t = i as f64 / fs;
            2.0 * (2.0 * PI * 10.0 * t).sin() + 0.8 * (2.0 * PI * 22.0 * t).cos()
        })
        .collect();
    let noisy: Vec<f64> = clean
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let t = i as f64 / fs;
            c + 1.5 * (2.0 * PI * 60.0 * t).sin() + 0.7 * (2.0 * PI * 120.0 * t).sin()
        })
        .collect();

    let notch = HarmonicNotchBank::new(fs, 60.0, 30.0, 4).unwrap();
    let notched = notch.filtfilt(&noisy).unwrap();

    let bessel = BesselCascade::lowpass(fs, 45.0, 4).unwrap();
    let smoothed = bessel.filtfilt(&notched).unwrap();

    let tree = wpd_decompose(&smoothed, WaveletFamily::Db4, 3).unwrap();
    assert_eq!(tree.num_leaves(), 8);
    let rec = wpd_reconstruct(&tree).unwrap();
    let max_err = smoothed
        .iter()
        .zip(rec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_err < 1e-10);
    assert!(tree.shannon_entropy() < 0.7);
}

#[test]
fn bdf_laplacian_csp_and_granger_multichannel_pipeline() {
    let fs = 256.0;
    let n = 512; // 2 seconds exact BDF records

    // 1. Round-trip 5-channel EEG through 24-bit BDF and apply Surface Laplacian.
    let common: Vec<f64> = (0..n)
        .map(|i| 20.0 * (2.0 * PI * 2.0 * i as f64 / fs).sin())
        .collect();
    let focal: Vec<f64> = (0..n)
        .map(|i| 8.0 * (2.0 * PI * 11.0 * i as f64 / fs).sin())
        .collect();

    let labels = ["Cz", "Fz", "Pz", "C3", "C4"];
    let mut sigs = Vec::new();
    for (idx, &lbl) in labels.iter().enumerate() {
        let data: Vec<f64> = if idx == 0 {
            common.iter().zip(focal.iter()).map(|(c, f)| c + f).collect()
        } else {
            common.clone()
        };
        sigs.push(Signal::new(data, fs).unwrap().with_label(lbl).with_unit("uV"));
    }

    let bdf_bytes = write_bdf(&sigs, &BdfWriteMeta::default()).unwrap();
    let parsed = parse_bdf(&bdf_bytes).unwrap();
    let rec = MultiChannelSignal::new(parsed.signals).unwrap();

    let coords = [
        (0.0, 0.0, 1.0),
        (0.0, 1.0, 0.0),
        (0.0, -1.0, 0.0),
        (-1.0, 0.0, 0.0),
        (1.0, 0.0, 0.0),
    ];
    let lap = surface_laplacian_from_coords(&rec, &coords, 4).unwrap();
    let cz_lap = lap.channel_by_label("Cz").unwrap().samples();
    let max_focal_err = cz_lap
        .iter()
        .zip(focal.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f64, f64::max);
    assert!(max_focal_err < 1e-2, "BDF + Laplacian focal error: {max_focal_err}");

    // 2. CSP motor imagery separation on synthetic 4-channel trials.
    let make_mi = |a_l: f64, a_r: f64, ph: f64| -> Matrix {
        let mut rows = vec![vec![0.0; 256]; 4];
        for t_i in 0..256 {
            let t = t_i as f64 / fs;
            let sl = a_l * (2.0 * PI * 10.0 * t + ph).sin();
            let sr = a_r * (2.0 * PI * 12.0 * t + 0.5 * ph).sin();
            let bg1 = 0.2 * (2.0 * PI * 5.0 * t).cos();
            let bg2 = 0.2 * (2.0 * PI * 17.0 * t + 0.7).sin();
            rows[0][t_i] = 0.9 * sl + 0.1 * sr + bg1;
            rows[1][t_i] = 0.7 * sl + 0.3 * sr + bg2;
            rows[2][t_i] = 0.2 * sl + 0.8 * sr + bg1;
            rows[3][t_i] = 0.1 * sl + 0.95 * sr - bg2;
        }
        Matrix::from_rows(&rows).unwrap()
    };
    let class_a = vec![make_mi(4.0, 0.5, 0.0), make_mi(4.0, 0.5, 0.6)];
    let class_b = vec![make_mi(0.5, 4.0, 0.2), make_mi(0.5, 4.0, 0.8)];
    let csp = fit_csp(&class_a, &class_b, 1).unwrap();
    let fa = csp.log_variance_features(&class_a[0]).unwrap();
    let fb = csp.log_variance_features(&class_b[0]).unwrap();
    assert!(fa[0] > fa[1] + 1.0 && fb[1] > fb[0] + 1.0);

    // 3. Granger causality confirms directed x -> y drive.
    let mut rng = DeterministicRng::new(2026);
    let mut gx = vec![0.0; 500];
    let mut gy = vec![0.0; 500];
    for t in 2..500 {
        gx[t] = 0.55 * gx[t - 1] + rng.next_gaussian();
        gy[t] = 0.35 * gy[t - 1] + 0.7 * gx[t - 1] + 0.4 * rng.next_gaussian();
    }
    let gc = granger_causality(&gx, &gy, 2).unwrap();
    assert!(gc.x_to_y > 0.4 && gc.y_to_x < 0.05);
}

#[test]
fn rsa_cardiorespiratory_and_cuffless_ptt_bp_pipeline() {
    let resp_fs = 20.0;
    let resp: Vec<f64> = (0..800)
        .map(|i| (2.0 * PI * 0.25 * (i as f64 / resp_fs)).sin())
        .collect();

    let mut t = 0.0;
    let mut r_peaks = vec![t];
    while t < 39.0 {
        t += 0.840 - 0.070 * (2.0 * PI * 0.25 * t).sin();
        r_peaks.push(t);
    }

    let rsa = compute_rsa(&r_peaks, &resp, resp_fs).unwrap();
    assert!(rsa.mean_rsa_rr_ms.unwrap() > 80.0);
    assert!(rsa.porges_bohrer_ln_ms2.unwrap() > 5.0);

    let cal_pts = [
        BpCalibrationPoint { ptt_ms: 170.0, sbp_mmhg: 135.0, dbp_mmhg: 86.0 },
        BpCalibrationPoint { ptt_ms: 210.0, sbp_mmhg: 120.0, dbp_mmhg: 78.0 },
        BpCalibrationPoint { ptt_ms: 250.0, sbp_mmhg: 108.0, dbp_mmhg: 71.0 },
    ];
    let cal = calibrate_ptt_bp(&cal_pts, BpModelKind::LogLinear).unwrap();
    let est = estimate_bp_from_ptt(190.0, &cal).unwrap();
    assert!(est.sbp_mmhg > 120.0 && est.sbp_mmhg < 135.0);
    assert!(est.dbp_mmhg > 78.0 && est.dbp_mmhg < 86.0);
    assert!(est.map_mmhg > est.dbp_mmhg && est.map_mmhg < est.sbp_mmhg);
}
