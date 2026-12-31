//! Pairwise time-domain Granger causality (Geweke, 1982) for directed
//! functional connectivity analysis between two biomedical time series (e.g., EEG channels).

use crate::error::{BiosignalError, Result};
use crate::linalg::{solve_linear, Matrix};
use crate::signal::validate_finite;

/// Directed pairwise time-domain Granger causality summary between `x` and `y`.
#[derive(Debug, Clone, PartialEq)]
pub struct GrangerResult {
    /// Autoregressive lag order `p` used in both restricted and unrestricted models.
    pub lag_order: usize,
    /// Geweke Granger causality index `ln(RSS_restricted / RSS_unrestricted)` for `x -> y` (`>= 0`).
    pub x_to_y: f64,
    /// Geweke Granger causality index `ln(RSS_restricted / RSS_unrestricted)` for `y -> x` (`>= 0`).
    pub y_to_x: f64,
    /// Standard OLS F-statistic testing `x -> y` (`df1 = p, df2 = N - 3*p`).
    pub f_x_to_y: f64,
    /// Standard OLS F-statistic testing `y -> x` (`df1 = p, df2 = N - 3*p`).
    pub f_y_to_x: f64,
    /// Net directed information flow (`x_to_y - y_to_x`; positive indicates `x` drives `y`).
    pub net_flow_x_to_y: f64,
}

fn fit_ols_rss(design_rows: &[Vec<f64>], target: &[f64]) -> Result<f64> {
    let m = design_rows.len();
    let k = design_rows[0].len();

    let mut xtx = Matrix::zeros(k, k)?;
    let mut xty = vec![0.0; k];

    for (row, &y) in design_rows.iter().zip(target.iter()) {
        for i in 0..k {
            let ri = row[i];
            xty[i] += ri * y;
            for (j, &rj) in row.iter().enumerate().take(k).skip(i) {
                let acc = xtx.get(i, j) + ri * rj;
                xtx.set(i, j, acc);
            }
        }
    }
    for i in 0..k {
        for j in 0..i {
            xtx.set(i, j, xtx.get(j, i));
        }
        xtx.set(i, i, xtx.get(i, i) + 1e-12);
    }

    let beta = solve_linear(&xtx, &xty)?;
    let mut rss = 0.0;
    for (row, &y) in design_rows.iter().zip(target.iter()) {
        let pred: f64 = row.iter().zip(beta.iter()).map(|(a, b)| a * b).sum();
        let resid = y - pred;
        rss += resid * resid;
    }
    let _ = m;
    Ok(rss.max(1e-30))
}

fn directed_gc(driver: &[f64], target: &[f64], p: usize) -> Result<(f64, f64)> {
    let n = target.len();
    let m = n - p;

    let mut y_vec = Vec::with_capacity(m);
    let mut x_restricted = Vec::with_capacity(m);
    let mut x_unrestricted = Vec::with_capacity(m);

    for t in p..n {
        y_vec.push(target[t]);
        let mut r_row = Vec::with_capacity(p);
        let mut u_row = Vec::with_capacity(2 * p);
        for lag in 1..=p {
            let y_lag = target[t - lag];
            r_row.push(y_lag);
            u_row.push(y_lag);
        }
        for lag in 1..=p {
            u_row.push(driver[t - lag]);
        }
        x_restricted.push(r_row);
        x_unrestricted.push(u_row);
    }

    let rss_r = fit_ols_rss(&x_restricted, &y_vec)?;
    let rss_u = fit_ols_rss(&x_unrestricted, &y_vec)?;

    let gc = (rss_r / rss_u).ln().max(0.0);
    let df2 = (m - 2 * p) as f64;
    let f_stat = (((rss_r - rss_u).max(0.0)) / p as f64) / (rss_u / df2);
    Ok((gc, f_stat))
}

/// Computes bidirectional time-domain Granger causality (`x -> y` and `y -> x`)
/// at autoregressive order `lag_order`.
pub fn granger_causality(x: &[f64], y: &[f64], lag_order: usize) -> Result<GrangerResult> {
    if x.is_empty() || y.is_empty() {
        return Err(BiosignalError::EmptySignal);
    }
    if x.len() != y.len() {
        return Err(BiosignalError::LengthMismatch {
            expected: x.len(),
            actual: y.len(),
        });
    }
    validate_finite(x)?;
    validate_finite(y)?;
    if lag_order == 0 {
        return Err(BiosignalError::InvalidParameter {
            name: "lag_order",
            reason: "lag_order must be >= 1",
        });
    }
    let min_len = 3 * lag_order + 2;
    if x.len() < min_len {
        return Err(BiosignalError::InsufficientSamples {
            required: min_len,
            actual: x.len(),
        });
    }

    let n = x.len() as f64;
    let mx = x.iter().sum::<f64>() / n;
    let my = y.iter().sum::<f64>() / n;
    let xc: Vec<f64> = x.iter().map(|&v| v - mx).collect();
    let yc: Vec<f64> = y.iter().map(|&v| v - my).collect();

    let (x_to_y, f_x_to_y) = directed_gc(&xc, &yc, lag_order)?;
    let (y_to_x, f_y_to_x) = directed_gc(&yc, &xc, lag_order)?;

    Ok(GrangerResult {
        lag_order,
        x_to_y,
        y_to_x,
        f_x_to_y,
        f_y_to_x,
        net_flow_x_to_y: x_to_y - y_to_x,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::synth::DeterministicRng;

    #[test]
    fn identifies_unidirectional_driver_x_to_y() {
        // Synthetic coupled AR(2) system: x[t] drives y[t] with 1- and 2-sample lags,
        // while y[t] does not feed back into x[t].
        let n = 600;
        let mut rng = DeterministicRng::new(101);
        let mut x = vec![0.0; n];
        let mut y = vec![0.0; n];

        for t in 2..n {
            x[t] = 0.6 * x[t - 1] - 0.25 * x[t - 2] + rng.next_gaussian();
            y[t] = 0.4 * y[t - 1] + 0.75 * x[t - 1] - 0.35 * x[t - 2] + 0.5 * rng.next_gaussian();
        }

        let res = granger_causality(&x, &y, 3).unwrap();
        assert!(
            res.x_to_y > 0.5,
            "expected strong x -> y Granger causality, got {}",
            res.x_to_y
        );
        assert!(
            res.y_to_x < 0.05,
            "expected negligible y -> x causality, got {}",
            res.y_to_x
        );
        assert!(res.f_x_to_y > 50.0);
        assert!(res.net_flow_x_to_y > 0.45);
    }

    #[test]
    fn rejects_mismatched_lengths_or_zero_lag() {
        assert!(granger_causality(&[1.0; 20], &[1.0; 18], 2).is_err());
        assert!(granger_causality(&[1.0; 20], &[1.0; 20], 0).is_err());
    }
}
