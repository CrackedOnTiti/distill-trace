//! Exact binomial tools.

fn log_pmf(k: u64, n: u64, p: f64) -> f64 {
    if p <= 0.0 {
        return if k == 0 { 0.0 } else { f64::NEG_INFINITY };
    }
    if p >= 1.0 {
        return if k == n { 0.0 } else { f64::NEG_INFINITY };
    }
    let (k, n) = (k as f64, n as f64);
    libm::lgamma(n + 1.0) - libm::lgamma(k + 1.0) - libm::lgamma(n - k + 1.0)
        + k * p.ln()
        + (n - k) * (-p).ln_1p()
}

/// P(X >= k) for X ~ Binomial(n, p).
pub fn binom_sf(k: u64, n: u64, p: f64) -> f64 {
    if k == 0 {
        return 1.0;
    }
    if k > n {
        return 0.0;
    }
    let logs: Vec<f64> = (k..=n).map(|i| log_pmf(i, n, p)).collect();
    let m = logs.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    if m == f64::NEG_INFINITY {
        return 0.0;
    }
    (m.exp() * logs.iter().map(|v| (v - m).exp()).sum::<f64>()).min(1.0)
}

/// P(X <= k) for X ~ Binomial(n, p).
pub fn binom_cdf(k: u64, n: u64, p: f64) -> f64 {
    1.0 - binom_sf(k + 1, n, p)
}

fn bisect(f: impl Fn(f64) -> bool) -> f64 {
    let (mut lo, mut hi) = (0.0f64, 1.0f64);
    for _ in 0..80 {
        let mid = 0.5 * (lo + hi);
        if f(mid) {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    0.5 * (lo + hi)
}

/// Exact two-sided Clopper-Pearson interval for a binomial proportion.
pub fn clopper_pearson(k: u64, n: u64, confidence: f64) -> (f64, f64) {
    if n == 0 {
        return (0.0, 1.0);
    }
    let a = (1.0 - confidence) / 2.0;
    let lower = if k == 0 {
        0.0
    } else {
        bisect(|p| binom_sf(k, n, p) >= a)
    };
    let upper = if k >= n {
        1.0
    } else {
        bisect(|p| binom_cdf(k, n, p) <= a)
    };
    (lower, upper)
}

/// One-sided upper confidence bound on a rate from k events in n trials.
pub fn upper_bound_rate(k: u64, n: u64, confidence: f64) -> f64 {
    if n == 0 || k >= n {
        return 1.0;
    }
    let a = 1.0 - confidence;
    bisect(|p| binom_cdf(k, n, p) <= a)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn comb(n: u64, k: u64) -> f64 {
        (0..k).fold(1.0, |acc, i| acc * (n - i) as f64 / (i + 1) as f64)
    }

    #[test]
    fn sf_matches_direct_sum() {
        let (n, p): (u64, f64) = (20, 0.3);
        for k in 0..=21 {
            let direct: f64 = (k..=n)
                .map(|i| comb(n, i) * p.powi(i as i32) * (1.0 - p).powi((n - i) as i32))
                .sum();
            assert!((binom_sf(k, n, p) - direct).abs() < 1e-12, "k={k}");
        }
    }

    #[test]
    fn tiny_p_values_do_not_underflow_to_garbage() {
        let p = binom_sf(40, 40, 0.1);
        assert!(p > 0.0 && (p.log10() + 40.0).abs() < 1e-9);
    }

    #[test]
    fn clopper_pearson_known_values() {
        let (lo, hi) = clopper_pearson(0, 10, 0.95);
        assert_eq!(lo, 0.0);
        assert!((hi - 0.3085).abs() < 1e-3);
        let (lo, hi) = clopper_pearson(5, 10, 0.95);
        assert!((lo - 0.1871).abs() < 1e-3 && (hi - 0.8129).abs() < 1e-3);
    }

    #[test]
    fn rule_of_three() {
        let u = upper_bound_rate(0, 300, 0.95);
        assert!((u - 0.01).abs() < 0.0002, "{u}");
    }
}
