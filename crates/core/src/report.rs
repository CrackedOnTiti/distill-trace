//! Evidence reports: the result of a check, written so that someone else can audit it.
//!
//! A p-value alone is not evidence anyone can act on. The report records what was
//! tested, on which files (by SHA-256), under which null hypothesis, what was found,
//! what the result does not show, and how to reproduce it.

use std::fmt::Write as _;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::error::Result;
use crate::evidence::{strength, Evidence};

/// Added to every natural-fingerprint report. In our experiments models that share the
/// owner's design and training recipe, but were trained on different data, matched the
/// owner's mistakes as often as distilled copies did.
pub const FINGERPRINT_LIMIT: &str = "A natural fingerprint measures similarity, not copying. \
     Models built with the same design and recipe as the owner's share its mistakes about as \
     often as distilled copies, so a match is a reason to investigate, not proof. Use a \
     reference panel that includes such models, and prefer a keyed watermark as evidence.";

pub const STANDARD_LIMITS: [&str; 5] = [
    "A positive result warrants review. A negative result cannot exclude exposure. Neither establishes legal rights, identity or timing.",
    "Hashes allow comparison with trusted originals. They do not authenticate the source, collection time or chain of custody.",
    "Binomial intervals and tails assume independent trials with a fixed rate. Correlated reference predictions can invalidate pooled bounds. Tests are unadjusted for multiple comparisons.",
    "Reference models stand in for innocent models. If they are weaker than, or different \
     from, realistic independent models, the null rate may be too low.",
    "The suspect was queried as a black box; a suspect that recognises the probe inputs \
     could answer them differently.",
];

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputFile {
    pub role: String,
    pub path: String,
    pub sha256: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Report {
    pub report_id: String,
    pub generated_utc: String,
    pub tool: String,
    pub check: String,
    pub inputs: Vec<InputFile>,
    pub evidence: Evidence,
    pub strength: String,
    pub limitations: Vec<String>,
    pub reproduce: String,
}

pub fn sha256_bytes(data: &[u8]) -> String {
    hex::encode(Sha256::digest(data))
}

pub fn sha256_file(path: &Path) -> Result<String> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 16];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(hex::encode(h.finalize()))
}

fn uuid_v4() -> String {
    let mut b = [0u8; 16];
    getrandom::fill(&mut b).expect("system randomness");
    b[6] = (b[6] & 0x0f) | 0x40;
    b[8] = (b[8] & 0x3f) | 0x80;
    let h = hex::encode(b);
    format!(
        "{}-{}-{}-{}-{}",
        &h[..8],
        &h[8..12],
        &h[12..16],
        &h[16..20],
        &h[20..]
    )
}

/// UTC timestamp, ISO 8601, without pulling in a date library.
pub fn utc_now() -> String {
    let secs = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    format_utc(secs)
}

pub fn format_utc(secs: i64) -> String {
    let days = secs.div_euclid(86_400);
    let rem = secs.rem_euclid(86_400);
    // civil-from-days (Howard Hinnant)
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!(
        "{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z",
        rem / 3600,
        rem % 3600 / 60,
        rem % 60
    )
}

pub fn build(
    evidence: Evidence,
    inputs: &[(&str, &Path)],
    command: &str,
    extra_limits: &[String],
) -> Result<Report> {
    let inputs = inputs
        .iter()
        .map(|(role, p)| {
            Ok(InputFile {
                role: role.to_string(),
                path: p.display().to_string(),
                sha256: sha256_file(p)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(build_from(evidence, inputs, command, extra_limits))
}

/// Same as [`build`], for inputs already hashed (files held in memory by the web page).
pub fn build_from(
    evidence: Evidence,
    inputs: Vec<InputFile>,
    command: &str,
    extra_limits: &[String],
) -> Report {
    let mut limitations: Vec<String> = extra_limits.to_vec();
    limitations.extend(STANDARD_LIMITS.iter().map(|s| s.to_string()));
    Report {
        report_id: uuid_v4(),
        generated_utc: utc_now(),
        tool: format!("distill-trace {}", env!("CARGO_PKG_VERSION")),
        check: evidence.check.clone(),
        strength: strength(evidence.p_value).into(),
        inputs,
        evidence,
        limitations,
        reproduce: command.into(),
    }
}

/// Limits that apply to a check beyond the standard ones.
pub fn extra_limits(check: &str) -> Vec<String> {
    if check == "watermark" {
        vec![]
    } else {
        vec![FINGERPRINT_LIMIT.to_string()]
    }
}

fn fmt_p(p: f64) -> String {
    if p == 0.0 {
        "< 1e-300".into()
    } else if p < 1e-3 {
        format!("{p:.2e}")
    } else {
        format!("{p:.4}")
    }
}

fn pct(x: f64) -> String {
    format!("{:.1}%", 100.0 * x)
}

pub fn to_markdown(r: &Report) -> String {
    let e = &r.evidence;
    let mut s = String::new();
    let _ = writeln!(s, "# Provenance evidence: {}\n", r.check);
    let _ = writeln!(s, "- Report: `{}`", r.report_id);
    let _ = writeln!(s, "- Generated: {} with {}\n", r.generated_utc, r.tool);
    let _ = writeln!(s, "## Question\n");
    let _ = writeln!(
        s,
        "Does the suspect model reproduce behaviour that an independently trained model would \
         rarely show, at a rate that is unlikely under the null hypothesis below?\n"
    );
    let _ = writeln!(s, "## Inputs\n\n| Role | File | SHA-256 |\n|---|---|---|");
    for i in &r.inputs {
        let _ = writeln!(s, "| {} | `{}` | `{}` |", i.role, i.path, i.sha256);
    }
    let _ = writeln!(s, "\n## Result\n\n| | |\n|---|---|");
    let _ = writeln!(s, "| Probes | {} |", e.n_probes);
    let _ = writeln!(
        s,
        "| Suspect matches | {} ({}, 95% CI {} to {}) |",
        e.matches,
        pct(e.rate),
        pct(e.rate_ci95.0),
        pct(e.rate_ci95.1)
    );
    let _ = writeln!(s, "| Null rate | {:.4} ({}) |", e.null_rate, e.null_source);
    let _ = writeln!(
        s,
        "| p-value (one-sided exact binomial) | {} |",
        fmt_p(e.p_value)
    );
    let _ = writeln!(s, "| Threshold | {} |", e.alpha);
    let _ = writeln!(s, "| Decision | **{}** |", e.decision);
    let _ = writeln!(s, "| Strength | {} |", r.strength);
    if !e.reference_rates.is_empty() {
        let rr: Vec<String> = e.reference_rates.iter().map(|&x| pct(x)).collect();
        let _ = writeln!(s, "| Reference model rates | {} |", rr.join(", "));
    }
    if let Some(rp) = e.empirical_rank_p {
        let _ = writeln!(s, "| Rank among references | p = {rp:.3} |");
    }
    if !e.notes.is_empty() {
        let _ = writeln!(s, "\n## Notes\n");
        for n in &e.notes {
            let _ = writeln!(s, "- {n}");
        }
    }
    let _ = writeln!(s, "\n## What this does not show\n");
    for l in &r.limitations {
        let _ = writeln!(s, "- {l}");
    }
    let _ = writeln!(s, "\n## Reproduce\n\n```\n{}\n```", r.reproduce);
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dates() {
        assert_eq!(format_utc(0), "1970-01-01T00:00:00Z");
        assert_eq!(format_utc(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(format_utc(1_798_675_200), "2026-12-31T00:00:00Z");
    }

    #[test]
    fn uuid_shape() {
        let u = uuid_v4();
        assert_eq!(u.len(), 36);
        assert_eq!(&u[14..15], "4");
    }

    #[test]
    fn strength_scale() {
        assert_eq!(strength(1e-12), "very strong");
        assert_eq!(strength(0.2), "none");
    }
}
