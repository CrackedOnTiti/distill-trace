//! Python bindings. The Python package `distill_trace` wraps these in a friendlier API;
//! evidence and reports cross the boundary as JSON so both sides share one schema.

use distill_trace_core as core;
use numpy::{PyArray2, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;

/// Answers to send back and, per row, the planted class if the row was marked.
type Marked<'py> = (Bound<'py, PyArray2<f64>>, Vec<Option<usize>>);

fn err(e: core::Error) -> PyErr {
    PyValueError::new_err(e.to_string())
}

fn json<T: serde::Serialize>(v: &T) -> PyResult<String> {
    serde_json::to_string(v).map_err(|e| PyValueError::new_err(e.to_string()))
}

#[pyclass(module = "distill_trace._core")]
struct Watermark {
    inner: core::Watermark,
}

#[pymethods]
impl Watermark {
    #[new]
    #[pyo3(signature = (key, rate=0.05, max_rate=0.10, dominant=0.9, mode="swap", quantize=Some(255)))]
    fn new(
        key: &[u8],
        rate: f64,
        max_rate: f64,
        dominant: f64,
        mode: &str,
        quantize: Option<u32>,
    ) -> PyResult<Self> {
        let cfg = core::Config {
            rate,
            max_rate,
            dominant,
            mode: mode.parse().map_err(err)?,
            quantize,
        };
        Ok(Watermark {
            inner: core::Watermark::new(key, cfg).map_err(err)?,
        })
    }

    /// Watermark a batch. Returns (answers, planted) where planted[i] is None for rows
    /// left as they were.
    fn apply<'py>(
        &mut self,
        py: Python<'py>,
        inputs: PyReadonlyArrayDyn<'py, f64>,
        probs: PyReadonlyArrayDyn<'py, f64>,
    ) -> PyResult<Marked<'py>> {
        let ishape = inputs.shape().to_vec();
        let pshape = probs.shape().to_vec();
        if pshape.len() != 2 || ishape.first() != pshape.first() {
            return Err(PyValueError::new_err(
                "probs must be (N, K) with one row per input",
            ));
        }
        let x = inputs
            .as_slice()
            .map_err(|_| PyValueError::new_err("inputs must be C-contiguous"))?
            .to_vec();
        let mut p = probs
            .as_slice()
            .map_err(|_| PyValueError::new_err("probs must be C-contiguous"))?
            .to_vec();
        let item_shape = if ishape.len() > 1 {
            ishape[1..].to_vec()
        } else {
            vec![1]
        };
        let planted = py
            .detach(|| self.inner.apply(&x, &item_shape, &mut p, pshape[1]))
            .map_err(err)?;
        let out = numpy::PyArray1::from_vec(py, p).reshape([pshape[0], pshape[1]])?;
        Ok((out, planted))
    }

    fn reset(&mut self) {
        self.inner.reset()
    }

    #[getter]
    fn n_answered(&self) -> u64 {
        self.inner.n_answered()
    }

    #[getter]
    fn n_marked(&self) -> u64 {
        self.inner.n_marked()
    }

    #[getter]
    fn label_error_rate(&self) -> f64 {
        self.inner.label_error_rate()
    }

    /// List of (index, digest, true_label, planted_label).
    fn triggers<'py>(&self, py: Python<'py>) -> Vec<(u64, Bound<'py, PyBytes>, usize, usize)> {
        self.inner
            .triggers()
            .iter()
            .map(|t| {
                (
                    t.index,
                    PyBytes::new(py, &t.digest),
                    t.true_label,
                    t.planted_label,
                )
            })
            .collect()
    }

    fn __repr__(&self) -> String {
        let c = self.inner.config();
        format!(
            "Watermark(rate={}, max_rate={}, mode={:?}, answered={}, marked={})",
            c.rate,
            c.max_rate,
            c.mode,
            self.inner.n_answered(),
            self.inner.n_marked()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (x, quantize=Some(255)))]
fn input_digest<'py>(
    py: Python<'py>,
    x: PyReadonlyArrayDyn<'py, f64>,
    quantize: Option<u32>,
) -> PyResult<Bound<'py, PyBytes>> {
    let shape = x.shape().to_vec();
    let v = x
        .as_slice()
        .map_err(|_| PyValueError::new_err("x must be C-contiguous"))?;
    let d = core::digest::input_digest(v, &shape, quantize).map_err(err)?;
    Ok(PyBytes::new(py, &d))
}

#[pyfunction]
#[pyo3(signature = (suspect, planted, num_classes, references, alpha=0.01, null="max"))]
fn verify_watermark(
    suspect: Vec<i64>,
    planted: Vec<i64>,
    num_classes: usize,
    references: Vec<Vec<i64>>,
    alpha: f64,
    null: &str,
) -> PyResult<String> {
    let ev = core::verify::verify_watermark(
        &suspect,
        &planted,
        num_classes,
        &references,
        alpha,
        null.parse().map_err(err)?,
    )
    .map_err(err)?;
    json(&ev)
}

#[pyfunction]
#[pyo3(signature = (owner, suspect, references, truth, alpha=0.01))]
fn shared_errors(
    owner: Vec<i64>,
    suspect: Vec<i64>,
    references: Vec<Vec<i64>>,
    truth: Vec<i64>,
    alpha: f64,
) -> PyResult<String> {
    json(
        &core::fingerprint::shared_errors(&owner, &suspect, &references, &truth, alpha)
            .map_err(err)?,
    )
}

#[pyfunction]
#[pyo3(signature = (owner, select, min_agree=0.5))]
fn idiosyncratic_probes(
    owner: Vec<i64>,
    select: Vec<Vec<i64>>,
    min_agree: f64,
) -> PyResult<Vec<usize>> {
    core::fingerprint::idiosyncratic_probes(&owner, &select, min_agree).map_err(err)
}

#[pyfunction]
#[pyo3(signature = (owner, suspect, select, calibrate, alpha=0.01, min_agree=0.5))]
fn idiosyncrasy(
    owner: Vec<i64>,
    suspect: Vec<i64>,
    select: Vec<Vec<i64>>,
    calibrate: Vec<Vec<i64>>,
    alpha: f64,
    min_agree: f64,
) -> PyResult<String> {
    json(
        &core::fingerprint::idiosyncrasy(&owner, &suspect, &select, &calibrate, alpha, min_agree)
            .map_err(err)?,
    )
}

#[pyfunction]
#[pyo3(signature = (hit_rate, null_rate, alpha=0.01, max_n=100_000,power=0.8))]
fn triggers_needed(
    hit_rate: f64,
    null_rate: f64,
    alpha: f64,
    max_n: u64,
    power: f64,
) -> PyResult<Option<u64>> {
    Ok(trigger_plan(hit_rate, null_rate, alpha, power, max_n)?.map(|p| p.0))
}

#[pyfunction]
#[pyo3(signature = (hit_rate, null_rate, alpha=0.01, power=0.8,max_n=100_000))]
fn trigger_plan(
    hit_rate: f64,
    null_rate: f64,
    alpha: f64,
    power: f64,
    max_n: u64,
) -> PyResult<Option<(u64, u64)>> {
    core::verify::trigger_plan(hit_rate, null_rate, alpha, power, max_n).map_err(err)
}

#[pyfunction]
fn binom_sf(k: u64, n: u64, p: f64) -> PyResult<f64> {
    if !(0.0..=1.0).contains(&p) {
        return Err(PyValueError::new_err("p must lie in [0,1]"));
    }
    Ok(core::stats::binom_sf(k, n, p))
}

#[pyfunction]
#[pyo3(signature = (k, n, confidence=0.95))]
fn clopper_pearson(k: u64, n: u64, confidence: f64) -> PyResult<(f64, f64)> {
    if k > n || !(confidence > 0.0 && confidence < 1.0) {
        return Err(PyValueError::new_err("need k <= n and confidence in (0,1)"));
    }
    Ok(core::stats::clopper_pearson(k, n, confidence))
}

#[pyfunction]
#[pyo3(signature = (k, n, confidence=0.95))]
fn upper_bound_rate(k: u64, n: u64, confidence: f64) -> PyResult<f64> {
    if k > n || !(confidence > 0.0 && confidence < 1.0) {
        return Err(PyValueError::new_err("need k <= n and confidence in (0,1)"));
    }
    Ok(core::stats::upper_bound_rate(k, n, confidence))
}

#[pyfunction]
fn strength(p: f64) -> &'static str {
    core::evidence::strength(p)
}

/// Build a report from evidence JSON and (role, path) pairs. Returns report JSON.
#[pyfunction]
#[pyo3(signature = (evidence_json, inputs, command, extra_limits=Vec::new()))]
fn build_report(
    evidence_json: &str,
    inputs: Vec<(String, String)>,
    command: &str,
    extra_limits: Vec<String>,
) -> PyResult<String> {
    let ev: core::Evidence =
        serde_json::from_str(evidence_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    let paths: Vec<(String, std::path::PathBuf)> =
        inputs.into_iter().map(|(r, p)| (r, p.into())).collect();
    let refs: Vec<(&str, &std::path::Path)> = paths
        .iter()
        .map(|(r, p)| (r.as_str(), p.as_path()))
        .collect();
    json(&core::report::build(ev, &refs, command, &extra_limits).map_err(err)?)
}

#[pyfunction]
fn report_markdown(report_json: &str) -> PyResult<String> {
    let r: core::report::Report =
        serde_json::from_str(report_json).map_err(|e| PyValueError::new_err(e.to_string()))?;
    Ok(core::report::to_markdown(&r))
}

/// Run the command line; `argv[0]` is the program name. Returns the exit status.
#[pyfunction]
fn run_cli(py: Python<'_>, argv: Vec<String>) -> i32 {
    py.detach(|| core::cli::run(argv))
}

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Watermark>()?;
    m.add_function(wrap_pyfunction!(input_digest, m)?)?;
    m.add_function(wrap_pyfunction!(verify_watermark, m)?)?;
    m.add_function(wrap_pyfunction!(shared_errors, m)?)?;
    m.add_function(wrap_pyfunction!(idiosyncratic_probes, m)?)?;
    m.add_function(wrap_pyfunction!(idiosyncrasy, m)?)?;
    m.add_function(wrap_pyfunction!(trigger_plan, m)?)?;
    m.add_function(wrap_pyfunction!(triggers_needed, m)?)?;
    m.add_function(wrap_pyfunction!(binom_sf, m)?)?;
    m.add_function(wrap_pyfunction!(clopper_pearson, m)?)?;
    m.add_function(wrap_pyfunction!(upper_bound_rate, m)?)?;
    m.add_function(wrap_pyfunction!(strength, m)?)?;
    m.add_function(wrap_pyfunction!(build_report, m)?)?;
    m.add_function(wrap_pyfunction!(report_markdown, m)?)?;
    m.add_function(wrap_pyfunction!(run_cli, m)?)?;
    Ok(())
}
