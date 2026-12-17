//! Stable digests of model inputs.
//!
//! The watermark decides from the digest alone, so the digest has to be identical on
//! every platform and from every language binding. The layout is fixed and versioned:
//!
//! ```text
//! SHA-256( "distill-trace/input/v1"
//!          || ndim as u32 LE || each dim as u64 LE
//!          || quantize as u32 LE (0 = raw float32)
//!          || values )
//! ```
//!
//! With quantisation `q`, every value `v` (expected in `[0, 1]`) becomes
//! `clamp(round_half_even(v * q), 0, q)` stored as u16 LE, so tiny float differences within a bin
//! (float32 vs float64, a decode round trip) do not change the digest. Without it,
//! values are stored as float32 LE.

use sha2::{Digest, Sha256};

use crate::error::{bail, Result};

pub const DIGEST_TAG: &[u8] = b"distill-trace/input/v1";
pub type InputDigest = [u8; 32];

pub fn input_digest(values: &[f64], shape: &[usize], quantize: Option<u32>) -> Result<InputDigest> {
    let Some(n) = shape.iter().try_fold(1usize, |a, b| a.checked_mul(*b)) else {
        bail!("shape overflow")
    };
    if n == 0 || n != values.len() {
        bail!("shape {:?} holds {} values, got {}", shape, n, values.len());
    }
    if let Some(q) = quantize {
        if q == 0 || q > u16::MAX as u32 {
            bail!("quantize must be in 1..=65535");
        }
    }
    let mut h = Sha256::new();
    h.update(DIGEST_TAG);
    h.update((shape.len() as u32).to_le_bytes());
    for d in shape {
        h.update((*d as u64).to_le_bytes());
    }
    h.update(quantize.unwrap_or(0).to_le_bytes());
    let mut buf = Vec::with_capacity(values.len() * 4);
    for &v in values {
        if !v.is_finite() || (quantize.is_none() && !(v as f32).is_finite()) {
            bail!("input contains a non-finite value");
        }
        match quantize {
            Some(q) => {
                let q = q as f64;
                let r = (v * q).round_ties_even().clamp(0.0, q) as u16;
                buf.extend_from_slice(&r.to_le_bytes());
            }
            None => buf.extend_from_slice(&(v as f32).to_le_bytes()),
        }
    }
    h.update(&buf);
    Ok(h.finalize().into())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn known_vector() {
        // pinned so that a change of layout is caught
        let d = input_digest(&[0.0, 0.5, 1.0, 0.25], &[2, 2], Some(255)).unwrap();
        assert_eq!(
            hex::encode(d),
            "29a4040211b5a94efb0d4e245d0507b6b9aa0c8975d7922f671bc6c56c394f60"
        );
    }

    #[test]
    fn quantisation_absorbs_float_noise() {
        let a = input_digest(&[0.5; 16], &[4, 4], Some(255)).unwrap();
        let b = input_digest(&[0.5 + 1e-7; 16], &[4, 4], Some(255)).unwrap();
        assert_eq!(a, b);
        let c = input_digest(&[0.5; 16], &[4, 4], None).unwrap();
        let e = input_digest(&[0.5 + 1e-3; 16], &[4, 4], None).unwrap();
        assert_ne!(c, e);
    }

    #[test]
    fn shape_is_part_of_the_digest() {
        let a = input_digest(&[0.1; 16], &[4, 4], Some(255)).unwrap();
        let b = input_digest(&[0.1; 16], &[16], Some(255)).unwrap();
        assert_ne!(a, b);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(input_digest(&[0.1; 3], &[2, 2], Some(255)).is_err());
        assert!(input_digest(&[f64::NAN; 4], &[2, 2], Some(255)).is_err());
        assert!(input_digest(&[0.1; 4], &[2, 2], Some(0)).is_err());
    }
}
