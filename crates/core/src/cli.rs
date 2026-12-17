//! The `distill-trace` command line.
//!
//! Every command reads and writes NumPy files, so it works with any framework: the owner
//! exports query inputs and raw probabilities, and a suspect's answers are label (or
//! probability) arrays obtained by querying it on the probes.
//!
//! Exit status: 0 when a check is positive (or a command succeeded), 1 when a check
//! reaches no conclusion, 2 on errors.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use clap::{Args, Parser, Subcommand};

use crate::error::{bail, Error, Result};
use crate::evidence::Evidence;
use crate::fingerprint;
use crate::npy::{load_npy, load_npz, save_npy, save_npz, Array};
use crate::report;
use crate::verify::{trigger_plan, verify_watermark, Null};
use crate::watermark::{Config, Mode, Watermark};

#[derive(Parser, Debug)]
#[command(
    name = "distill-trace",
    version,
    about = "Provenance checks for models copied through a prediction API"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand, Debug)]
enum Cmd {
    /// Create a secret watermark key (256 bits, hex)
    Keygen {
        #[arg(long)]
        out: PathBuf,
        #[arg(long)]
        force: bool,
    },
    /// Watermark a batch of API answers and keep the trigger set
    Mark {
        #[command(flatten)]
        wm: WmArgs,
        /// .npy for the answers to return
        #[arg(long)]
        out: PathBuf,
        /// .npz trigger set to keep
        #[arg(long)]
        triggers: PathBuf,
    },
    /// Rebuild the trigger set from a query log
    Triggers {
        #[command(flatten)]
        wm: WmArgs,
        #[arg(long)]
        out: PathBuf,
    },
    /// Test a suspect for the watermark
    Verify {
        #[arg(long)]
        triggers: PathBuf,
        /// .npy of the suspect's labels or probabilities on the trigger inputs
        #[arg(long)]
        suspect: PathBuf,
        /// Same, for independent models the owner controls
        #[arg(long, num_args = 0..)]
        reference: Vec<PathBuf>,
        #[arg(long)]
        num_classes: usize,
        #[arg(long, default_value = "max")]
        null: Null,
        #[command(flatten)]
        out: OutArgs,
    },
    /// Natural fingerprint check (no watermark needed)
    Fingerprint {
        #[arg(long, default_value = "idiosyncrasy", value_parser = ["idiosyncrasy", "shared-errors"])]
        method: String,
        #[arg(long)]
        owner: PathBuf,
        #[arg(long)]
        suspect: PathBuf,
        /// References used to choose the probes (idiosyncrasy)
        #[arg(long, num_args = 0..)]
        select: Vec<PathBuf>,
        /// References used to measure the null
        #[arg(long, num_args = 0..)]
        reference: Vec<PathBuf>,
        /// True labels (shared-errors)
        #[arg(long)]
        labels: Option<PathBuf>,
        #[arg(long, default_value_t = 0.5)]
        min_agree: f64,
        #[command(flatten)]
        out: OutArgs,
    },
    /// How many triggers a check needs
    Plan {
        #[arg(long)]
        hit_rate: f64,
        #[arg(long)]
        null_rate: f64,
        #[arg(long, default_value_t = 0.01)]
        alpha: f64,
        #[arg(long, default_value_t = 0.8)]
        power: f64,
        /// Share of queries that get marked, to convert triggers into attacker queries
        #[arg(long)]
        mark_rate: Option<f64>,
    },
    /// Open the checks in a local web page (127.0.0.1 only)
    Serve {
        /// Port on 127.0.0.1 (0 picks a free one)
        #[arg(long, default_value_t = 8080)]
        port: u16,
        /// Do not open a browser
        #[arg(long)]
        no_open: bool,
    },
}

#[derive(Args, Debug)]
struct WmArgs {
    /// Hex key file from `keygen`
    #[arg(long)]
    key: PathBuf,
    /// .npy of query inputs, in query order, values in [0, 1]
    #[arg(long)]
    inputs: PathBuf,
    /// .npy of the model's raw probabilities (N, K)
    #[arg(long)]
    probs: PathBuf,
    #[arg(long, default_value_t = 0.05)]
    rate: f64,
    /// Prefix cap. Set to 1 for order-independent marks with fixed model outputs.
    #[arg(long, default_value_t = 0.10)]
    max_rate: f64,
    #[arg(long, default_value_t = 0.9)]
    dominant: f64,
    /// dominant: the planted class gets `--dominant`; swap: top class and planted class trade places (harder to filter)
    #[arg(long, default_value = "swap")]
    mode: Mode,
    /// Quantisation levels for the input digest (0 hashes raw float32)
    #[arg(long, default_value_t = 255)]
    quantize: u32,
    #[arg(long)]
    force: bool,
}

#[derive(Args, Debug)]
struct OutArgs {
    #[arg(long, default_value_t = 0.01)]
    alpha: f64,
    /// JSON evidence record
    #[arg(long)]
    json: Option<PathBuf>,
    /// Markdown evidence report
    #[arg(long)]
    report: Option<PathBuf>,
    #[arg(long)]
    force: bool,
}

fn same_file(a: &Path, b: &Path) -> bool {
    match (std::fs::canonicalize(a), std::fs::canonicalize(b)) {
        (Ok(x), Ok(y)) => x == y,
        _ => false,
    }
}

fn check_outputs(outputs: &[&Path], inputs: &[&Path], force: bool) -> Result<()> {
    for o in outputs {
        if inputs.iter().any(|i| same_file(o, i)) {
            bail!("refusing to overwrite an input file: {}", o.display());
        }
        if o.exists() && !force {
            bail!("{} exists; pass --force to overwrite", o.display());
        }
    }
    Ok(())
}

fn read_key(path: &Path) -> Result<zeroize::Zeroizing<Vec<u8>>> {
    let text = zeroize::Zeroizing::new(
        std::fs::read_to_string(path)
            .map_err(|e| Error::new(format!("{}: {e}", path.display())))?,
    );
    parse_key(&text).map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

/// Decode a key file's text (hex, as written by `keygen`).
pub(crate) fn parse_key(text: &str) -> Result<zeroize::Zeroizing<Vec<u8>>> {
    let key = zeroize::Zeroizing::new(
        hex::decode(text.trim()).map_err(|_| Error::new("key file must contain hex"))?,
    );
    if key.len() < crate::watermark::MIN_KEY_BYTES {
        bail!(
            "key is shorter than {} bytes",
            crate::watermark::MIN_KEY_BYTES
        );
    }
    Ok(key)
}

/// A new 256-bit key, hex encoded.
pub(crate) fn new_key_hex() -> Result<zeroize::Zeroizing<String>> {
    let mut k = zeroize::Zeroizing::new([0u8; 32]);
    getrandom::fill(k.as_mut()).map_err(|e| Error::new(e.to_string()))?;
    Ok(zeroize::Zeroizing::new(hex::encode(k.as_ref())))
}

fn write_key(path: &Path) -> Result<()> {
    let text = zeroize::Zeroizing::new(format!("{}\n", new_key_hex()?.as_str()));
    let mut opts = std::fs::OpenOptions::new();
    opts.write(true).create(true).truncate(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        opts.mode(0o600);
    }
    use std::io::Write;
    opts.open(path)?.write_all(text.as_bytes())?;
    Ok(())
}

pub(crate) struct Session {
    pub(crate) wm: Watermark,
    pub(crate) inputs: Array,
    pub(crate) item_shape: Vec<usize>,
    pub(crate) answers: Vec<f64>,
}

impl Session {
    pub(crate) fn num_classes(&self) -> usize {
        self.answers.len() / self.inputs.shape[0].max(1)
    }
}

fn run_session(a: &WmArgs) -> Result<Session> {
    let cfg = Config {
        rate: a.rate,
        max_rate: a.max_rate,
        dominant: a.dominant,
        mode: a.mode,
        quantize: (a.quantize > 0).then_some(a.quantize),
    };
    mark_arrays(
        &read_key(&a.key)?,
        load_npy(&a.inputs)?,
        load_npy(&a.probs)?,
        cfg,
    )
}

/// Answer every logged query through the watermark, in query order.
pub(crate) fn mark_arrays(key: &[u8], inputs: Array, probs: Array, cfg: Config) -> Result<Session> {
    if probs.shape.len() != 2 {
        bail!("probabilities must be (N, K), got {:?}", probs.shape);
    }
    let (n, k) = (probs.shape[0], probs.shape[1]);
    if n == 0 {
        bail!("empty query log");
    }
    if inputs.shape.first() != Some(&n) {
        bail!("{} inputs for {} probability rows", inputs.len(), n);
    }
    let mut wm = Watermark::new(key, cfg)?;
    let item_shape = if inputs.shape.len() == 1 {
        vec![1]
    } else {
        inputs.shape[1..].to_vec()
    };
    let x = inputs.as_f64();
    let mut answers = probs.as_f64();
    let item: usize = item_shape.iter().product::<usize>().max(1);
    for s in (0..n).step_by(256) {
        let e = (s + 256).min(n);
        wm.apply(
            &x[s * item..e * item],
            &item_shape,
            &mut answers[s * k..e * k],
            k,
        )?;
    }
    Ok(Session {
        wm,
        inputs,
        item_shape,
        answers,
    })
}

/// The arrays of a trigger set file: inputs, planted and true labels, query index, digest.
pub(crate) fn trigger_arrays(s: &Session) -> Vec<(&'static str, Array)> {
    let t = s.wm.triggers();
    let item: usize = s.item_shape.iter().product::<usize>().max(1);
    let x = s.inputs.as_f64();
    let mut xs = Vec::with_capacity(t.len() * item);
    for tr in t {
        let i = tr.index as usize;
        xs.extend_from_slice(&x[i * item..(i + 1) * item]);
    }
    let mut shape = vec![t.len()];
    shape.extend_from_slice(&s.item_shape);
    let m = t.len();
    vec![
        ("x", Array::f64(shape, xs)),
        (
            "planted",
            Array::i64(vec![m], t.iter().map(|t| t.planted_label as i64).collect()),
        ),
        (
            "true",
            Array::i64(vec![m], t.iter().map(|t| t.true_label as i64).collect()),
        ),
        (
            "index",
            Array::i64(vec![m], t.iter().map(|t| t.index as i64).collect()),
        ),
        (
            "digest",
            Array::i64(
                vec![m, 32],
                t.iter()
                    .flat_map(|t| t.digest.iter().map(|&b| b as i64))
                    .collect(),
            ),
        ),
    ]
}

fn save_triggers(s: &Session, path: &Path) -> Result<()> {
    let arrays = trigger_arrays(s);
    let named: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (*n, a)).collect();
    save_npz(path, &named)
}

fn emit(ev: Evidence, inputs: &[(&str, &Path)], out: &OutArgs, command: &str) -> Result<i32> {
    let mut outs = Vec::new();
    if let Some(p) = &out.json {
        outs.push(p.as_path());
    }
    if let Some(p) = &out.report {
        outs.push(p.as_path());
    }
    let in_paths: Vec<&Path> = inputs.iter().map(|(_, p)| *p).collect();
    check_outputs(&outs, &in_paths, out.force)?;
    let positive = ev.positive;
    let extra = report::extra_limits(&ev.check);
    let rec = report::build(ev, inputs, command, &extra)?;
    println!(
        "{}: {} (p = {:.3e}, strength: {})",
        rec.check, rec.evidence.decision, rec.evidence.p_value, rec.strength
    );
    if let Some(p) = &out.json {
        std::fs::write(
            p,
            serde_json::to_string_pretty(&rec).map_err(|e| Error::new(e.to_string()))? + "\n",
        )?;
    }
    if let Some(p) = &out.report {
        std::fs::write(p, report::to_markdown(&rec))?;
    }
    if out.json.is_none() && out.report.is_none() {
        println!(
            "{}",
            serde_json::to_string_pretty(&rec.evidence).map_err(|e| Error::new(e.to_string()))?
        );
    }
    Ok(if positive { 0 } else { 1 })
}

fn labels(path: &Path) -> Result<Vec<i64>> {
    load_npy(path)?
        .labels()
        .map_err(|e| Error::new(format!("{}: {e}", path.display())))
}

pub(crate) fn shell_quote(s: &str) -> String {
    if !s.is_empty()
        && s.chars()
            .all(|c| c.is_ascii_alphanumeric() || "-_./=:,".contains(c))
    {
        s.to_string()
    } else {
        format!("'{}'", s.replace('\'', "'\\''"))
    }
}

fn dispatch(cli: Cli, command: &str) -> Result<i32> {
    match cli.cmd {
        Cmd::Keygen { out, force } => {
            check_outputs(&[&out], &[], force)?;
            write_key(&out)?;
            println!("wrote a 256-bit key to {} (keep it secret)", out.display());
            Ok(0)
        }
        Cmd::Mark { wm, out, triggers } => {
            check_outputs(
                &[&out, &triggers],
                &[&wm.inputs, &wm.probs, &wm.key],
                wm.force,
            )?;
            let s = run_session(&wm)?;
            save_npy(
                &out,
                &Array::f64(vec![s.inputs.shape[0], s.num_classes()], s.answers.clone()),
            )?;
            save_triggers(&s, &triggers)?;
            println!(
                "answered {} queries, marked {} ({:.2}% label changes); triggers in {}",
                s.wm.n_answered(),
                s.wm.n_marked(),
                100.0 * s.wm.label_error_rate(),
                triggers.display()
            );
            Ok(0)
        }
        Cmd::Triggers { wm, out } => {
            check_outputs(&[&out], &[&wm.inputs, &wm.probs, &wm.key], wm.force)?;
            let s = run_session(&wm)?;
            save_triggers(&s, &out)?;
            println!(
                "rebuilt {} triggers from {} logged queries -> {}",
                s.wm.triggers().len(),
                s.wm.n_answered(),
                out.display()
            );
            Ok(0)
        }
        Cmd::Verify {
            triggers,
            suspect,
            reference,
            num_classes,
            null,
            out,
        } => {
            let planted = load_npz(&triggers, &["planted"])?
                .remove(0)
                .class_labels(num_classes)?;
            let sus = load_npy(&suspect)?.class_labels(num_classes)?;
            let refs = reference
                .iter()
                .map(|p| load_npy(p)?.class_labels(num_classes))
                .collect::<Result<Vec<_>>>()?;
            let ev = verify_watermark(&sus, &planted, num_classes, &refs, out.alpha, null)?;
            let roles: Vec<String> = (0..reference.len())
                .map(|i| format!("reference {}", i + 1))
                .collect();
            let mut inputs: Vec<(&str, &Path)> =
                vec![("triggers", &triggers), ("suspect answers", &suspect)];
            inputs.extend(
                roles
                    .iter()
                    .map(|r| r.as_str())
                    .zip(reference.iter().map(|p| p.as_path())),
            );
            emit(ev, &inputs, &out, command)
        }
        Cmd::Fingerprint {
            method,
            owner,
            suspect,
            select,
            reference,
            labels: truth,
            min_agree,
            out,
        } => {
            let o = labels(&owner)?;
            let s = labels(&suspect)?;
            let refs = reference
                .iter()
                .map(|p| labels(p))
                .collect::<Result<Vec<_>>>()?;
            let mut inputs: Vec<(String, &Path)> = vec![
                ("owner answers".into(), &owner),
                ("suspect answers".into(), &suspect),
            ];
            let ev = if method == "shared-errors" {
                let Some(t) = &truth else {
                    bail!("--labels is required for shared-errors")
                };
                inputs.push(("true labels".into(), t));
                fingerprint::shared_errors(&o, &s, &refs, &labels(t)?, out.alpha)?
            } else {
                if select.is_empty() || reference.is_empty() {
                    bail!("idiosyncrasy needs --select and --reference model answers");
                }
                let sel = select
                    .iter()
                    .map(|p| labels(p))
                    .collect::<Result<Vec<_>>>()?;
                inputs.extend(
                    select
                        .iter()
                        .enumerate()
                        .map(|(i, p)| (format!("selection ref {}", i + 1), p.as_path())),
                );
                fingerprint::idiosyncrasy(&o, &s, &sel, &refs, out.alpha, min_agree)?
            };
            inputs.extend(
                reference
                    .iter()
                    .enumerate()
                    .map(|(i, p)| (format!("reference {}", i + 1), p.as_path())),
            );
            let inputs: Vec<(&str, &Path)> = inputs.iter().map(|(r, p)| (r.as_str(), *p)).collect();
            emit(ev, &inputs, &out, command)
        }
        Cmd::Plan {
            hit_rate,
            null_rate,
            alpha,
            mark_rate,
            power,
        } => {
            if mark_rate.is_some_and(|m| !(m > 0.0 && m <= 1.0)) {
                bail!("mark rate must lie in (0,1]");
            }
            match trigger_plan(hit_rate, null_rate, alpha, power, 100_000)? {
                None => {
                    println!("not reachable within 100000 triggers");
                    Ok(1)
                }
                Some((n, c)) => {
                    println!(
                    "{n} triggers, reject at {c} or more matches (target power {power}) for a model that repeats {:.0}% of them (null {null_rate:.3}, alpha {alpha})",
                    100.0 * hit_rate
                );
                    if let Some(m) = mark_rate.filter(|m| *m > 0.0) {
                        println!(
                        "at a mark rate of {:.1}%, about {} attacker queries in expectation (independent usable marks, no guarantee)",
                        100.0 * m,
                        (n as f64 / m).ceil()
                    );
                    }
                    Ok(0)
                }
            }
        }
        Cmd::Serve { port, no_open } => crate::serve::run(port, !no_open),
    }
}

/// Run the command line with these arguments (the first one is the program name).
pub fn run<I, T>(args: I) -> i32
where
    I: IntoIterator<Item = T>,
    T: Into<OsString> + Clone,
{
    let args: Vec<OsString> = args.into_iter().map(Into::into).collect();
    let command = std::iter::once("distill-trace".to_string())
        .chain(
            args.iter()
                .skip(1)
                .map(|a| shell_quote(&a.to_string_lossy())),
        )
        .collect::<Vec<_>>()
        .join(" ");
    let cli = match Cli::try_parse_from(&args) {
        Ok(c) => c,
        Err(e) => {
            let _ = e.print();
            return if e.use_stderr() { 2 } else { 0 };
        }
    };
    match dispatch(cli, &command) {
        Ok(code) => code,
        Err(e) => {
            eprintln!("error: {e}");
            2
        }
    }
}
