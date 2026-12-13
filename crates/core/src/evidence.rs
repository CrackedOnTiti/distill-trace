//! The result of a provenance check, shared by watermark and fingerprint tests.

use serde::{Deserialize, Serialize};

use crate::stats::{binom_sf, clopper_pearson, upper_bound_rate};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Evidence {
    /// `watermark`, `fingerprint/shared-errors` or `fingerprint/idiosyncrasy`.
    pub check: String,
    pub n_probes: u64,
    /// Probes on which the suspect gave the incriminating answer.
    pub matches: u64,
    pub rate: f64,
    pub rate_ci95: (f64, f64),
    /// Match rate assumed for a model that is not a copy.
    pub null_rate: f64,
    pub null_source: String,
    /// One-sided exact binomial p-value of `matches` under `null_rate`.
    pub p_value: f64,
    pub alpha: f64,
    pub positive: bool,
    pub decision: String,
    pub reference_matches: Vec<u64>,
    pub reference_rates: Vec<f64>,
    /// Rank of the suspect among the reference models (1 / (refs + 1) at best).
    pub empirical_rank_p: Option<f64>,
    pub notes: Vec<String>,
}

pub(crate) fn rate(k: u64, n: u64) -> f64 {
    if n == 0 {
        0.0
    } else {
        k as f64 / n as f64
    }
}

/// Evidence from reference models only: the null is the pooled 95% upper bound, and the
/// suspect must also beat every reference to count.
pub(crate) fn from_references(
    check: &str,
    matches: u64,
    n: u64,
    reference_matches: Vec<u64>,
    alpha: f64,
    mut notes: Vec<String>,
) -> Evidence {
    let reference_rates: Vec<f64> = reference_matches.iter().map(|&m| rate(m, n)).collect();
    let pooled_k: u64 = reference_matches.iter().sum();
    let null_rate = upper_bound_rate(pooled_k, n * reference_matches.len() as u64, 0.95);
    let p_value = binom_sf(matches, n, null_rate);
    let r = rate(matches, n);
    let beaten_by = reference_rates.iter().filter(|&&x| x >= r).count();
    let rank_p = (1 + beaten_by) as f64 / (1 + reference_rates.len()) as f64;
    if beaten_by > 0 {
        notes.push("an unrelated reference model scores at least as high as the suspect".into());
    }
    let floor = 1.0 / (1 + reference_rates.len()) as f64;
    let positive = p_value < alpha && rank_p <= alpha.max(floor);
    Evidence {
        check: check.into(),
        n_probes: n,
        matches,
        rate: r,
        rate_ci95: clopper_pearson(matches, n, 0.95),
        null_rate,
        null_source: format!(
            "pooled reference models, 95% upper bound ({} models)",
            reference_matches.len()
        ),
        p_value,
        alpha,
        positive,
        decision: if positive {
            "fingerprint match"
        } else {
            "no conclusion"
        }
        .into(),
        reference_matches,
        reference_rates,
        empirical_rank_p: Some(rank_p),
        notes,
    }
}

/// Plain-language strength for a p-value. Wording is deliberately cautious.
pub fn strength(p: f64) -> &'static str {
    if p < 1e-9 {
        "very strong"
    } else if p < 1e-4 {
        "strong"
    } else if p < 1e-2 {
        "moderate"
    } else if p < 5e-2 {
        "weak"
    } else {
        "none"
    }
}
