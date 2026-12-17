//! Keyed label watermark for a prediction API.
//!
//! The owner wraps the model's output. For a small, key-dependent share of inputs the
//! API answers with a chosen wrong class instead of the model's own top-1. Selection and
//! the planted class both come from an HMAC of the input digest.
//! With fixed model outputs, max_rate=1 makes answers independent of order.
//! A lower cap may veto a selection. Replay from reset in the original order
//! with the same inputs, probabilities, configuration and key.
//!
//! A model distilled from these answers tends to repeat the planted labels on the
//! marked inputs, while an independently trained model has no reason to. The idea is
//! DAWN (Szyller et al., 2021), adapted to APIs that return full probability vectors.
//!
//! Two ways to write a marked answer:
//!
//! * [`Mode::Dominant`]: the planted class gets `dominant` probability, the rest is
//!   spread evenly. Strong signal, but the flat tail makes the marked rows easy to spot.
//! * [`Mode::Swap`]: the planted class and the top-1 swap probabilities. The answer has
//!   the shape of an honest one and cannot be filtered on its shape alone.

use std::collections::HashSet;

use hmac::{Hmac, KeyInit, Mac};
use serde::{Deserialize, Serialize};
use sha2::Sha256;
use zeroize::Zeroizing;

use crate::digest::{input_digest, InputDigest};
use crate::error::{bail, Result};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    Dominant,
    Swap,
}

impl std::str::FromStr for Mode {
    type Err = crate::error::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s {
            "dominant" => Ok(Mode::Dominant),
            "swap" => Ok(Mode::Swap),
            _ => bail!("mode must be 'dominant' or 'swap', got {s:?}"),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct Config {
    /// Expected share of inputs that are marked.
    pub rate: f64,
    /// Hard cap on the share of answers whose label differs from the model's own.
    pub max_rate: f64,
    /// Probability of the planted class in `Dominant` mode.
    pub dominant: f64,
    pub mode: Mode,
    /// Quantisation used by the input digest (`None` hashes raw float32).
    pub quantize: Option<u32>,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            rate: 0.05,
            max_rate: 0.10,
            dominant: 0.9,
            mode: Mode::Dominant,
            quantize: Some(255),
        }
    }
}

/// One marked query.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Trigger {
    /// Position of the query in the session (0-based, across all batches).
    pub index: u64,
    pub digest: InputDigest,
    pub true_label: usize,
    pub planted_label: usize,
}

pub const MIN_KEY_BYTES: usize = 16;

pub struct Watermark {
    key: Zeroizing<Vec<u8>>,
    cfg: Config,
    n_answered: u64,
    n_marked: u64,
    triggers: Vec<Trigger>,
    seen: HashSet<InputDigest>,
}

impl std::fmt::Debug for Watermark {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // never print the key
        f.debug_struct("Watermark")
            .field("cfg", &self.cfg)
            .field("n_answered", &self.n_answered)
            .field("n_marked", &self.n_marked)
            .finish_non_exhaustive()
    }
}

type HmacSha256 = Hmac<Sha256>;

impl Watermark {
    pub fn new(key: &[u8], cfg: Config) -> Result<Self> {
        if key.len() < MIN_KEY_BYTES {
            bail!("key must be at least {MIN_KEY_BYTES} bytes");
        }
        if !(0.0..=1.0).contains(&cfg.rate) || !(0.0..=1.0).contains(&cfg.max_rate) {
            bail!("rate and max_rate must be in [0, 1]");
        }
        if !(cfg.dominant > 0.0 && cfg.dominant <= 1.0) {
            bail!("dominant must be in (0, 1]");
        }
        if matches!(cfg.quantize, Some(0 | 65536..)) {
            bail!("quantize must be in 1..=65535");
        }
        Ok(Watermark {
            key: Zeroizing::new(key.to_vec()),
            cfg,
            n_answered: 0,
            n_marked: 0,
            triggers: Vec::new(),
            seen: HashSet::new(),
        })
    }

    pub fn config(&self) -> &Config {
        &self.cfg
    }

    /// Start a new session: counters and the trigger log are cleared.
    pub fn reset(&mut self) {
        self.n_answered = 0;
        self.n_marked = 0;
        self.triggers.clear();
        self.seen.clear();
    }

    fn mac(&self, digest: &InputDigest) -> [u8; 32] {
        let mut m =
            <HmacSha256 as KeyInit>::new_from_slice(&self.key).expect("HMAC takes any key length");
        m.update(digest);
        m.finalize().into_bytes().into()
    }

    /// Planted class for an input with this digest and model label, if it is marked.
    pub fn decide(&self, digest: &InputDigest, label: usize, num_classes: usize) -> Option<usize> {
        if num_classes < 2 || label >= num_classes {
            return None;
        }
        let mac = self.mac(digest);
        let u = u64::from_be_bytes(mac[..8].try_into().unwrap()) as f64 / 2f64.powi(64);
        if self.cfg.rate < 1.0 && u >= self.cfg.rate {
            return None;
        }
        let offset =
            1 + (u32::from_be_bytes(mac[8..12].try_into().unwrap()) as usize) % (num_classes - 1);
        Some((label + offset) % num_classes)
    }

    /// Watermark a batch in place.
    ///
    /// `inputs` holds `n` items of `item_shape` back to back; `probs` is `n x num_classes`
    /// row-major. Returns the planted class for each row that was marked.
    pub fn apply(
        &mut self,
        inputs: &[f64],
        item_shape: &[usize],
        probs: &mut [f64],
        num_classes: usize,
    ) -> Result<Vec<Option<usize>>> {
        let Some(item) = item_shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) else {
            bail!("input shape overflow")
        };
        if inputs.is_empty() || item == 0 || num_classes < 2 {
            bail!("empty input shape or fewer than two classes");
        }
        if inputs.len() % item != 0 {
            bail!("inputs do not split into items of shape {item_shape:?}");
        }
        let n = inputs.len() / item;
        if n.checked_mul(num_classes) != Some(probs.len()) {
            bail!(
                "expected {n} x {num_classes} probabilities, got {}",
                probs.len()
            );
        }
        // Validate the whole batch before consuming any cap budget.
        validate_probs(probs, num_classes)?;
        if self.cfg.mode == Mode::Dominant && self.cfg.dominant <= 1.0 / num_classes as f64 {
            bail!("dominant must exceed 1/K");
        }
        if inputs
            .iter()
            .any(|&v| !v.is_finite() || (self.cfg.quantize.is_none() && !(v as f32).is_finite()))
        {
            bail!("non-finite input or float32 overflow");
        }
        let mut out = vec![None; n];
        for i in 0..n {
            let row = &mut probs[i * num_classes..(i + 1) * num_classes];
            let top = argmax(row);
            let index = self.n_answered;
            self.n_answered += 1;
            let digest = input_digest(
                &inputs[i * item..(i + 1) * item],
                item_shape,
                self.cfg.quantize,
            )?;
            let Some(planted) = self.decide(&digest, top, num_classes) else {
                continue;
            };
            if (self.n_marked + 1) as f64 > self.cfg.max_rate * self.n_answered as f64 {
                continue;
            }
            match self.cfg.mode {
                Mode::Swap => {
                    if row.iter().filter(|&&p| p == row[top]).count() > 1 {
                        continue; // no unique planted maximum
                    }
                    row.swap(top, planted);
                }
                Mode::Dominant => {
                    let rest = (1.0 - self.cfg.dominant) / (num_classes - 1) as f64;
                    row.iter_mut().for_each(|p| *p = rest);
                    row[planted] = self.cfg.dominant;
                }
            }
            self.n_marked += 1;
            out[i] = Some(planted);
            if self.seen.insert(digest) {
                self.triggers.push(Trigger {
                    index,
                    digest,
                    true_label: top,
                    planted_label: planted,
                });
            }
        }
        Ok(out)
    }

    pub fn n_answered(&self) -> u64 {
        self.n_answered
    }

    pub fn n_marked(&self) -> u64 {
        self.n_marked
    }

    pub fn label_error_rate(&self) -> f64 {
        if self.n_answered == 0 {
            0.0
        } else {
            self.n_marked as f64 / self.n_answered as f64
        }
    }

    pub fn triggers(&self) -> &[Trigger] {
        &self.triggers
    }
}

pub(crate) fn validate_probs(values: &[f64], k: usize) -> Result<()> {
    if k < 2
        || values.is_empty()
        || values.chunks(k).any(|row| {
            row.len() != k
                || row.iter().any(|p| !(0.0..=1.0).contains(p))
                || (row.iter().sum::<f64>() - 1.0).abs() > 1e-6
        })
    {
        bail!("expected finite probabilities in [0,1] summing to one per row");
    }
    Ok(())
}

pub(crate) fn argmax(row: &[f64]) -> usize {
    // first maximum, like numpy.argmax
    let mut best = 0;
    for (i, &v) in row.iter().enumerate() {
        if v > row[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: &[u8] = b"0123456789abcdef-test";

    fn batch(n: usize, seed: u64) -> (Vec<f64>, Vec<f64>) {
        // small deterministic generator, enough for tests
        let mut s = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let mut next = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (s >> 11) as f64 / (1u64 << 53) as f64
        };
        let x: Vec<f64> = (0..n * 16).map(|_| next()).collect();
        let mut p = Vec::with_capacity(n * 10);
        for _ in 0..n {
            let row: Vec<f64> = (0..10).map(|_| next().powi(3) + 1e-3).collect();
            let s: f64 = row.iter().sum();
            p.extend(row.into_iter().map(|v| v / s));
        }
        (x, p)
    }

    fn cfg(rate: f64, mode: Mode) -> Config {
        Config {
            rate,
            mode,
            max_rate: 1.0,
            ..Config::default()
        }
    }

    #[test]
    fn deterministic_across_sessions() {
        let (x, p) = batch(300, 1);
        let mut a = p.clone();
        let mut b = p.clone();
        Watermark::new(KEY, cfg(0.2, Mode::Dominant))
            .unwrap()
            .apply(&x, &[4, 4], &mut a, 10)
            .unwrap();
        Watermark::new(KEY, cfg(0.2, Mode::Dominant))
            .unwrap()
            .apply(&x, &[4, 4], &mut b, 10)
            .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn key_changes_the_marks() {
        let (x, p) = batch(300, 2);
        let mut w1 = Watermark::new(KEY, cfg(0.2, Mode::Dominant)).unwrap();
        let mut w2 = Watermark::new(b"another-key-of-16+", cfg(0.2, Mode::Dominant)).unwrap();
        w1.apply(&x, &[4, 4], &mut p.clone(), 10).unwrap();
        w2.apply(&x, &[4, 4], &mut p.clone(), 10).unwrap();
        let d1: HashSet<_> = w1.triggers().iter().map(|t| t.digest).collect();
        let d2: HashSet<_> = w2.triggers().iter().map(|t| t.digest).collect();
        assert!(!d1.is_empty() && d1 != d2);
    }

    #[test]
    fn marked_rows_are_wrong_and_dominant() {
        let (x, p) = batch(300, 3);
        let mut q = p.clone();
        let mut w = Watermark::new(KEY, cfg(0.2, Mode::Dominant)).unwrap();
        let out = w.apply(&x, &[4, 4], &mut q, 10).unwrap();
        for (i, planted) in out.iter().enumerate() {
            let row = &q[i * 10..(i + 1) * 10];
            assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-9);
            match planted {
                Some(c) => {
                    assert_ne!(*c, argmax(&p[i * 10..(i + 1) * 10]));
                    assert_eq!(argmax(row), *c);
                    assert!((row[*c] - 0.9).abs() < 1e-12);
                }
                None => assert_eq!(row, &p[i * 10..(i + 1) * 10]),
            }
        }
        assert_eq!(w.n_marked() as usize, out.iter().flatten().count());
    }

    #[test]
    fn swap_keeps_the_row_shape() {
        let (x, p) = batch(300, 4);
        let mut q = p.clone();
        let mut w = Watermark::new(KEY, cfg(0.2, Mode::Swap)).unwrap();
        let out = w.apply(&x, &[4, 4], &mut q, 10).unwrap();
        assert!(w.n_marked() > 0);
        for i in 0..300 {
            let mut a = p[i * 10..(i + 1) * 10].to_vec();
            let mut b = q[i * 10..(i + 1) * 10].to_vec();
            a.sort_by(f64::total_cmp);
            b.sort_by(f64::total_cmp);
            assert_eq!(a, b);
            if let Some(c) = out[i] {
                assert_eq!(argmax(&q[i * 10..(i + 1) * 10]), c);
            }
        }
    }

    #[test]
    fn cap_holds_after_every_batch() {
        let (x, p) = batch(1000, 5);
        let mut w = Watermark::new(
            KEY,
            Config {
                rate: 0.5,
                max_rate: 0.1,
                ..Config::default()
            },
        )
        .unwrap();
        let mut q = p.clone();
        for s in (0..1000).step_by(37) {
            let e = (s + 37).min(1000);
            w.apply(&x[s * 16..e * 16], &[4, 4], &mut q[s * 10..e * 10], 10)
                .unwrap();
            assert!(w.label_error_rate() <= 0.1 + 1e-12);
        }
    }

    #[test]
    fn rate_is_roughly_respected() {
        let (x, p) = batch(4000, 6);
        let mut w = Watermark::new(KEY, cfg(0.05, Mode::Dominant)).unwrap();
        w.apply(&x, &[4, 4], &mut p.clone(), 10).unwrap();
        let r = w.label_error_rate();
        assert!(r > 0.03 && r < 0.07, "{r}");
    }

    #[test]
    fn trigger_indices_follow_the_session() {
        let (x, p) = batch(200, 7);
        let mut w = Watermark::new(KEY, cfg(0.3, Mode::Dominant)).unwrap();
        let mut q = p.clone();
        w.apply(&x[..100 * 16], &[4, 4], &mut q[..1000], 10)
            .unwrap();
        w.apply(&x[100 * 16..], &[4, 4], &mut q[1000..], 10)
            .unwrap();
        for t in w.triggers() {
            let i = t.index as usize;
            assert_eq!(argmax(&q[i * 10..(i + 1) * 10]), t.planted_label);
        }
    }

    #[test]
    fn bad_arguments() {
        assert!(Watermark::new(b"short", Config::default()).is_err());
        assert!(Watermark::new(
            KEY,
            Config {
                rate: 2.0,
                ..Config::default()
            }
        )
        .is_err());
        assert!(Watermark::new(
            KEY,
            Config {
                dominant: 0.0,
                ..Config::default()
            }
        )
        .is_err());
        let mut w = Watermark::new(KEY, Config::default()).unwrap();
        assert!(w.apply(&[0.0; 15], &[4, 4], &mut [0.1; 10], 10).is_err());
    }

    #[test]
    fn debug_does_not_leak_the_key() {
        let w = Watermark::new(KEY, Config::default()).unwrap();
        assert!(!format!("{w:?}").contains("0123456789"));
    }
}
