//! Natural fingerprints: provenance signals that need no preparation.
//!
//! A watermark has to be planted before the copying happens. A fingerprint uses what the
//! teacher already does. The two checks here behave very differently:
//!
//! * [`shared_errors`]: how often the suspect repeats the owner's exact wrong answer on
//!   inputs the owner gets wrong. Intuitive and unreliable: errors cluster on genuinely
//!   hard inputs, so an independent model of similar design can share them at a high
//!   rate. Kept because it is the check people reach for first; the reference
//!   calibration shows when it would accuse the wrong party.
//! * [`idiosyncrasy`]: inputs where the owner disagrees with the consensus of models it
//!   is not related to. Agreeing with the owner there is unusual for an independent model
//!   and expected for a copy. Probes are chosen with one group of reference models and
//!   the null is measured on a second, disjoint group, so selection cannot bias the test.
//!
//! All functions work on label arrays over the same probe inputs.

use crate::error::{bail, Result};
use crate::evidence::{from_references, Evidence};
use crate::verify::count_matches;

fn check_len(name: &str, a: &[i64], n: usize) -> Result<()> {
    if a.len() != n {
        bail!("{name} has {} answers for {n} probes", a.len());
    }
    Ok(())
}

pub fn shared_errors(
    owner: &[i64],
    suspect: &[i64],
    references: &[Vec<i64>],
    truth: &[i64],
    alpha: f64,
) -> Result<Evidence> {
    if !(alpha > 0.0 && alpha < 1.0) {
        bail!("alpha must lie strictly between zero and one");
    }
    let n = owner.len();
    check_len("suspect", suspect, n)?;
    check_len("truth", truth, n)?;
    for r in references {
        check_len("reference", r, n)?;
    }
    if references.is_empty() {
        bail!("shared-errors needs reference models to calibrate the null");
    }
    let wrong: Vec<usize> = (0..n).filter(|&i| owner[i] != truth[i]).collect();
    if wrong.is_empty() {
        bail!("the owner makes no mistakes on these probes");
    }
    let pick = |a: &[i64]| wrong.iter().map(|&i| a[i]).collect::<Vec<_>>();
    let yo = pick(owner);
    let m = count_matches(&pick(suspect), &yo);
    let refs = references
        .iter()
        .map(|r| count_matches(&pick(r), &yo))
        .collect();
    Ok(from_references(
        "fingerprint/shared-errors",
        m,
        wrong.len() as u64,
        refs,
        alpha,
        vec!["errors concentrate on hard inputs; read together with the reference rates".into()],
    ))
}

/// Probes where the owner's label differs from the selection references' majority, and
/// at least `min_agree` of those references agree on that majority.
pub fn idiosyncratic_probes(
    owner: &[i64],
    select: &[Vec<i64>],
    min_agree: f64,
) -> Result<Vec<usize>> {
    if !(0.0..=1.0).contains(&min_agree) {
        bail!("min_agree must be in [0,1]");
    }
    if select.len() < 2 {
        bail!("need at least two selection references");
    }
    let n = owner.len();
    for r in select {
        check_len("selection reference", r, n)?;
    }
    let mut out = Vec::new();
    for i in 0..n {
        let mut counts: std::collections::BTreeMap<i64, usize> = Default::default();
        for r in select {
            *counts.entry(r[i]).or_default() += 1;
        }
        // majority label; ties broken by the smallest label, like numpy argmax
        let (maj, c) =
            counts.iter().fold(
                (i64::MIN, 0usize),
                |best, (&l, &c)| if c > best.1 { (l, c) } else { best },
            );
        if maj != owner[i] && c as f64 / select.len() as f64 >= min_agree {
            out.push(i);
        }
    }
    Ok(out)
}

pub fn idiosyncrasy(
    owner: &[i64],
    suspect: &[i64],
    select: &[Vec<i64>],
    calibrate: &[Vec<i64>],
    alpha: f64,
    min_agree: f64,
) -> Result<Evidence> {
    if !(alpha > 0.0 && alpha < 1.0) {
        bail!("alpha must lie strictly between zero and one");
    }
    let n = owner.len();
    check_len("suspect", suspect, n)?;
    if calibrate.is_empty() {
        bail!("need calibration references, disjoint from the selection ones");
    }
    for c in calibrate {
        check_len("calibration reference", c, n)?;
        if select.iter().any(|s| s == c) {
            bail!("a calibration reference is identical to a selection reference");
        }
    }
    let idx = idiosyncratic_probes(owner, select, min_agree)?;
    if idx.is_empty() {
        bail!("no idiosyncratic probes found; use a larger or harder probe pool");
    }
    let pick = |a: &[i64]| idx.iter().map(|&i| a[i]).collect::<Vec<_>>();
    let yo = pick(owner);
    let m = count_matches(&pick(suspect), &yo);
    let refs = calibrate
        .iter()
        .map(|r| count_matches(&pick(r), &yo))
        .collect();
    Ok(from_references(
        "fingerprint/idiosyncrasy",
        m,
        idx.len() as u64,
        refs,
        alpha,
        vec![format!(
            "{} probes selected with {} references, null measured on {} others",
            idx.len(),
            select.len(),
            calibrate.len()
        )],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Lcg(u64);
    impl Lcg {
        fn next(&mut self) -> u64 {
            self.0 = self
                .0
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            self.0 >> 33
        }
        fn unit(&mut self) -> f64 {
            self.next() as f64 / (1u64 << 31) as f64
        }
    }

    const N: usize = 600;

    fn truth() -> Vec<i64> {
        let mut g = Lcg(99);
        (0..N).map(|_| (g.next() % 10) as i64).collect()
    }

    fn model(err: f64, seed: u64, base: Option<&[i64]>, copy: f64) -> Vec<i64> {
        let mut g = Lcg(seed);
        let t = truth();
        (0..N)
            .map(|i| {
                let mut y = t[i];
                if g.unit() < err {
                    y = (y + 1 + (g.next() % 9) as i64) % 10;
                }
                if let Some(b) = base {
                    if g.unit() < copy {
                        y = b[i];
                    }
                }
                y
            })
            .collect()
    }

    #[test]
    fn shared_errors_detects_a_close_copy() {
        let owner = model(0.15, 1, None, 0.0);
        let copy = model(0.15, 2, Some(&owner), 0.9);
        let refs: Vec<_> = (10..14).map(|s| model(0.15, s, None, 0.0)).collect();
        let ev = shared_errors(&owner, &copy, &refs, &truth(), 0.01).unwrap();
        assert!(ev.positive);
    }

    #[test]
    fn shared_errors_does_not_conclude_when_a_reference_looks_alike() {
        let owner = model(0.15, 1, None, 0.0);
        let innocent = model(0.15, 3, None, 0.0);
        let lookalike = model(0.15, 4, Some(&owner), 0.5);
        let ev = shared_errors(
            &owner,
            &innocent,
            &[lookalike, model(0.15, 5, None, 0.0)],
            &truth(),
            0.01,
        )
        .unwrap();
        assert!(!ev.positive);
        assert!(ev
            .notes
            .iter()
            .any(|n| n.contains("reference model scores")));
    }

    #[test]
    fn idiosyncrasy_separates_copy_from_innocent() {
        let owner = model(0.15, 1, None, 0.0);
        let sel: Vec<_> = (20..25).map(|s| model(0.15, s, None, 0.0)).collect();
        let cal: Vec<_> = (30..35).map(|s| model(0.15, s, None, 0.0)).collect();
        let copy = model(0.15, 6, Some(&owner), 0.8);
        let innocent = model(0.15, 7, None, 0.0);
        assert!(
            idiosyncrasy(&owner, &copy, &sel, &cal, 0.01, 0.5)
                .unwrap()
                .positive
        );
        assert!(
            !idiosyncrasy(&owner, &innocent, &sel, &cal, 0.01, 0.5)
                .unwrap()
                .positive
        );
    }

    #[test]
    fn probes_are_owner_disagreements() {
        let owner = model(0.15, 1, None, 0.0);
        let t = truth();
        let idx = idiosyncratic_probes(&owner, &[t.clone(), t.clone(), t.clone()], 0.5).unwrap();
        assert!(!idx.is_empty());
        assert!(idx.iter().all(|&i| owner[i] != t[i]));
    }

    #[test]
    fn reference_groups_must_differ() {
        let r = model(0.1, 8, None, 0.0);
        let r2 = model(0.1, 9, None, 0.0);
        assert!(idiosyncrasy(
            &r,
            &r,
            &[r.clone(), r2],
            std::slice::from_ref(&r),
            0.01,
            0.5
        )
        .is_err());
    }
}
