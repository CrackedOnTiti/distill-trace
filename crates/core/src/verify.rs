//! Watermark verification: did a suspect model learn the planted labels?
//!
//! The test counts the marked inputs that the suspect labels with the planted class and
//! asks how surprising that count is for a model that never saw the watermarked answers.
//! The null hit rate is the important choice:
//!
//! * `Chance`: `1 / (K - 1)`, a model guessing among the wrong classes. Conservative
//!   for trained models, which rarely pick one specific wrong class.
//! * `Reference`: measured on independent models the owner controls, replaced by its
//!   one-sided 95% upper bound so a small reference sample cannot overstate the result.
//! * `Max`: the larger of the two (default).

use serde::{Deserialize, Serialize};

use crate::error::{bail, Result};
use crate::evidence::{rate, Evidence};
use crate::stats::{binom_sf, clopper_pearson, upper_bound_rate};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Null {
    Max,
    Chance,
    Reference,
}

impl std::str::FromStr for Null {
    type Err = crate::error::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "max" => Ok(Null::Max),
            "chance" => Ok(Null::Chance),
            "reference" => Ok(Null::Reference),
            _ => bail!("null must be 'max', 'chance' or 'reference', got {s:?}"),
        }
    }
}

pub fn count_matches(labels: &[i64], target: &[i64]) -> u64 {
    labels.iter().zip(target).filter(|(a, b)| a == b).count() as u64
}

/// One-sided exact binomial test of the suspect's hits on the trigger set.
pub fn verify_watermark(
    suspect: &[i64],
    planted: &[i64],
    num_classes: usize,
    references: &[Vec<i64>],
    alpha: f64,
    null: Null,
) -> Result<Evidence> {
    let n = planted.len();
    if n == 0 {
        bail!("empty trigger set: nothing to verify");
    }
    if num_classes < 2 {
        bail!("need at least two classes");
    }
    if suspect.len() != n {
        bail!("suspect gave {} answers for {} triggers", suspect.len(), n);
    }
    for (i, r) in references.iter().enumerate() {
        if r.len() != n {
            bail!(
                "reference {} gave {} answers for {} triggers",
                i + 1,
                r.len(),
                n
            );
        }
    }
    let k = count_matches(suspect, planted);
    let n = n as u64;
    let chance = 1.0 / (num_classes - 1) as f64;
    let ref_hits: Vec<u64> = references
        .iter()
        .map(|r| count_matches(r, planted))
        .collect();
    let ref_bound = (!references.is_empty())
        .then(|| upper_bound_rate(ref_hits.iter().sum(), n * references.len() as u64, 0.95));
    let ref_label = format!(
        "reference models, 95% upper bound ({} models)",
        references.len()
    );

    let (p0, source) = match (null, ref_bound) {
        (Null::Chance, _) | (Null::Max, None) => (chance, "chance 1/(K-1)".to_string()),
        (Null::Reference, None) => bail!("null 'reference' needs reference models"),
        (Null::Reference, Some(b)) => (b, ref_label),
        (Null::Max, Some(b)) if b >= chance => (b, ref_label),
        (Null::Max, Some(_)) => (
            chance,
            "chance 1/(K-1), stricter than the reference bound".into(),
        ),
    };
    let p = binom_sf(k, n, p0);
    let positive = p < alpha;
    let mut notes = Vec::new();
    if ref_hits.iter().any(|&h| h >= k) && k > 0 {
        notes.push("a reference model hits at least as often as the suspect".into());
    }
    Ok(Evidence {
        check: "watermark".into(),
        n_probes: n,
        matches: k,
        rate: rate(k, n),
        rate_ci95: clopper_pearson(k, n, 0.95),
        null_rate: p0,
        null_source: source,
        p_value: p,
        alpha,
        positive,
        decision: if positive {
            "watermark detected"
        } else {
            "not detected"
        }
        .into(),
        reference_rates: ref_hits.iter().map(|&h| rate(h, n)).collect(),
        reference_matches: ref_hits,
        empirical_rank_p: None,
        notes,
    })
}

/// Smallest trigger set where a model with `hit_rate` is expected to pass at `alpha`.
///
/// Uses the expected hit count (rounded down): a planning figure, not a guarantee.
pub fn triggers_needed(hit_rate: f64, null_rate: f64, alpha: f64, max_n: u64) -> Option<u64> {
    (1..=max_n).find(|&n| {
        let k = (hit_rate * n as f64).floor() as u64;
        k > 0 && binom_sf(k, n, null_rate) < alpha
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn planted() -> Vec<i64> {
        (0..40).map(|i| i % 10).collect()
    }

    #[test]
    fn copy_detected_innocent_not() {
        let p = planted();
        let copy: Vec<i64> = p
            .iter()
            .enumerate()
            .map(|(i, &c)| if i < 15 { c } else { (c + 1) % 10 })
            .collect();
        let innocent: Vec<i64> = p.iter().map(|c| (c + 3) % 10).collect();
        let ev = verify_watermark(
            &copy,
            &p,
            10,
            &[innocent.clone(), innocent.clone()],
            0.01,
            Null::Max,
        )
        .unwrap();
        assert_eq!(ev.matches, 15);
        assert!(ev.positive && ev.decision == "watermark detected");
        let ev = verify_watermark(&innocent, &p, 10, &[], 0.01, Null::Max).unwrap();
        assert_eq!(ev.matches, 0);
        assert!(!ev.positive && ev.decision == "not detected");
    }

    #[test]
    fn max_null_takes_the_reference_when_stricter() {
        let p = vec![0i64; 20];
        let noisy: Vec<i64> = (0..20).map(|i| if i < 10 { 0 } else { 1 }).collect();
        let ev = verify_watermark(&p, &p, 10, &[noisy], 0.01, Null::Max).unwrap();
        assert!(ev.null_rate > 0.5 && ev.null_source.starts_with("reference"));
    }

    #[test]
    fn refuses_bad_input() {
        assert!(verify_watermark(&[], &[], 10, &[], 0.01, Null::Max).is_err());
        assert!(verify_watermark(&[1], &[1, 2], 10, &[], 0.01, Null::Max).is_err());
        assert!(verify_watermark(&[1], &[1], 10, &[], 0.01, Null::Reference).is_err());
        assert!(verify_watermark(&[1], &[1], 10, &[vec![1, 2]], 0.01, Null::Max).is_err());
    }

    #[test]
    fn planning_is_monotone() {
        let a = triggers_needed(0.3, 1.0 / 9.0, 0.01, 100_000).unwrap();
        let b = triggers_needed(0.9, 1.0 / 9.0, 0.01, 100_000).unwrap();
        assert!(b < a);
    }
}
