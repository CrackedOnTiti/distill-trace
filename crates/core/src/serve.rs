//! `distill-trace serve`: the command line's checks in a local web page.
//!
//! The server listens on the loopback interface only. Its page (HTML, style sheet,
//! script and the demo case) is built into the binary and loads nothing from the
//! internet. Files chosen in the page are sent to this process, checked in memory and
//! never written to disk; results go back to the page, which offers them as downloads.
//!
//! Other web sites open in the same browser must not be able to drive the API, so every
//! API call needs the session token embedded in the page (another origin cannot read
//! it), a JSON content type (which a cross-site form cannot send) and a Host header
//! naming the loopback address (which defeats DNS rebinding).

use std::io::{Cursor, Read};
use std::net::{Ipv4Addr, SocketAddr};

use base64::engine::general_purpose::STANDARD as B64;
use base64::Engine as _;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use serde_json::{json, Value};
use tiny_http::{Header, Method, Request, Response, Server};

use crate::cli::{mark_arrays, new_key_hex, parse_key, shell_quote, trigger_arrays};
use crate::error::{bail, Error, Result};
use crate::fingerprint;
use crate::npy::{npy_bytes, npz_bytes, read_npy, read_npz, Array};
use crate::report::{self, InputFile};
use crate::verify::{trigger_plan, verify_watermark, Null};
use crate::watermark::{Config, Mode};

const VERSION: &str = env!("CARGO_PKG_VERSION");
const INDEX: &str = include_str!("web/index.html");
const SCRIPT: &str = include_str!("web/app.js");
const STYLE: &str = include_str!("web/app.css");
const TOKEN_HEADER: &str = "x-distill-trace-token";
/// Largest request body accepted (files travel base64-encoded inside JSON).
pub const MAX_BODY: usize = 256 << 20;

const CSP: &str = "default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; \
                   connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'";

/// The case study of the paper: one stolen copy, one innocent model, six reference
/// models, the owner's query log and key. The key is public: never use it for real.
const DEMO_FILES: &[(&str, &[u8])] = &[
    ("owner.key", include_bytes!("web/demo/owner.key")),
    ("triggers.npz", include_bytes!("web/demo/triggers.npz")),
    (
        "suspect_copy.npy",
        include_bytes!("web/demo/suspect_copy.npy"),
    ),
    (
        "suspect_innocent.npy",
        include_bytes!("web/demo/suspect_innocent.npy"),
    ),
    ("ref_cnn0.npy", include_bytes!("web/demo/ref_cnn0.npy")),
    ("ref_cnn1.npy", include_bytes!("web/demo/ref_cnn1.npy")),
    ("ref_cnn2.npy", include_bytes!("web/demo/ref_cnn2.npy")),
    ("ref_cnn3.npy", include_bytes!("web/demo/ref_cnn3.npy")),
    ("ref_cnn4.npy", include_bytes!("web/demo/ref_cnn4.npy")),
    ("ref_cnn5.npy", include_bytes!("web/demo/ref_cnn5.npy")),
];
/// The query log, stored compactly: inputs as 8-bit pixels (the benchmark's float32 images
/// are exactly `pixel / 255` in float32), raw probabilities as float64.
const DEMO_LOG: &[u8] = include_bytes!("web/demo/log.npz");

/// Start the server and answer requests until the process is stopped.
pub fn run(port: u16, open: bool) -> Result<i32> {
    let server = Server::http(SocketAddr::from((Ipv4Addr::LOCALHOST, port)))
        .map_err(|e| Error::new(format!("cannot listen on 127.0.0.1:{port}: {e}")))?;
    let port = server
        .server_addr()
        .to_ip()
        .map(|a| a.port())
        .unwrap_or(port);
    let app = App::new(port)?;
    let url = format!("http://127.0.0.1:{port}/");
    // one write, and errors ignored: whoever reads the address may close the pipe after it
    use std::io::Write as _;
    let _ = write!(
        std::io::stdout(),
        "distill-trace {VERSION} is serving {url}\n\
         local only: files you choose are checked in memory and never leave this machine\n\
         press Ctrl+C to stop\n"
    );
    let _ = std::io::stdout().flush();
    if open {
        open_browser(&url);
    }
    for mut req in server.incoming_requests() {
        let resp = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| app.handle(&mut req)))
            .unwrap_or_else(|_| Reply::error(500, "internal error"));
        let _ = req.respond(resp.into_response());
    }
    Ok(0)
}

fn open_browser(url: &str) {
    use std::process::{Command, Stdio};
    #[cfg(target_os = "windows")]
    let mut cmd = {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    };
    #[cfg(target_os = "macos")]
    let mut cmd = {
        let mut c = Command::new("open");
        c.arg(url);
        c
    };
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    let mut cmd = {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    let ok = cmd
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .is_ok();
    if !ok {
        eprintln!("could not start a browser; open {url} yourself");
    }
}

/// A response before it is handed to the HTTP library.
#[derive(Debug)]
pub struct Reply {
    pub status: u16,
    pub content_type: &'static str,
    pub body: Vec<u8>,
}

impl Reply {
    fn ok(content_type: &'static str, body: impl Into<Vec<u8>>) -> Self {
        Reply {
            status: 200,
            content_type,
            body: body.into(),
        }
    }

    fn json(status: u16, v: &Value) -> Self {
        Reply {
            status,
            content_type: "application/json",
            body: serde_json::to_vec(v).unwrap_or_default(),
        }
    }

    fn error(status: u16, msg: &str) -> Self {
        Reply::json(status, &json!({ "error": msg }))
    }

    fn into_response(self) -> Response<Cursor<Vec<u8>>> {
        let mut r = Response::from_data(self.body).with_status_code(self.status);
        let headers = [
            ("Content-Type", self.content_type),
            ("Content-Security-Policy", CSP),
            ("X-Content-Type-Options", "nosniff"),
            ("Referrer-Policy", "no-referrer"),
            ("Cache-Control", "no-store"),
            ("Cross-Origin-Opener-Policy", "same-origin"),
            ("Cross-Origin-Resource-Policy", "same-origin"),
        ];
        for (k, v) in headers {
            if let Ok(h) = Header::from_bytes(k.as_bytes(), v.as_bytes()) {
                r.add_header(h);
            }
        }
        r
    }
}

/// What the server needs to answer a request, apart from the request itself.
pub struct App {
    port: u16,
    token: String,
    index: String,
}

/// The parts of a request the server looks at.
pub struct Incoming<'a> {
    pub method: &'a str,
    pub url: &'a str,
    pub host: Option<&'a str>,
    pub origin: Option<&'a str>,
    pub content_type: Option<&'a str>,
    pub token: Option<&'a str>,
}

impl App {
    pub fn new(port: u16) -> Result<Self> {
        let token = new_key_hex()?[..32].to_string();
        let index = INDEX
            .replace("{{TOKEN}}", &token)
            .replace("{{VERSION}}", VERSION);
        Ok(App { port, token, index })
    }

    /// The session token the page sends with every API call.
    pub fn token(&self) -> &str {
        &self.token
    }

    fn handle(&self, req: &mut Request) -> Reply {
        let header = |name: &str| {
            req.headers()
                .iter()
                .find(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
                .map(|h| h.value.as_str().to_string())
        };
        let (host, origin, ctype, token) = (
            header("Host"),
            header("Origin"),
            header("Content-Type"),
            header(TOKEN_HEADER),
        );
        let method = match req.method() {
            Method::Get => "GET",
            Method::Post => "POST",
            _ => "OTHER",
        };
        let url = req.url().to_string();
        let mut body = Vec::new();
        if method == "POST" {
            let n = req
                .as_reader()
                .take(MAX_BODY as u64 + 1)
                .read_to_end(&mut body);
            if n.is_err() {
                return Reply::error(400, "could not read the request");
            }
            if body.len() > MAX_BODY {
                return Reply::error(413, "request too large (256 MiB at most)");
            }
        }
        self.answer(
            &Incoming {
                method,
                url: &url,
                host: host.as_deref(),
                origin: origin.as_deref(),
                content_type: ctype.as_deref(),
                token: token.as_deref(),
            },
            &body,
        )
    }

    fn host_ok(&self, host: Option<&str>) -> bool {
        let Some(h) = host else { return false };
        let h = h.trim().to_ascii_lowercase();
        h == format!("127.0.0.1:{}", self.port) || h == format!("localhost:{}", self.port)
    }

    fn origin_ok(&self, origin: Option<&str>) -> bool {
        match origin {
            None => true,
            Some(o) => {
                let o = o.trim().to_ascii_lowercase();
                o == format!("http://127.0.0.1:{}", self.port)
                    || o == format!("http://localhost:{}", self.port)
            }
        }
    }

    /// Route one request. Separate from the HTTP library so it can be tested directly.
    pub fn answer(&self, req: &Incoming, body: &[u8]) -> Reply {
        if !self.host_ok(req.host) {
            return Reply::error(403, "requests must be addressed to 127.0.0.1 or localhost");
        }
        let path = req.url.split(['?', '#']).next().unwrap_or("/");
        match (req.method, path) {
            ("GET", "/") | ("GET", "/index.html") => {
                Reply::ok("text/html; charset=utf-8", self.index.clone())
            }
            ("GET", "/app.js") => Reply::ok("text/javascript; charset=utf-8", SCRIPT),
            ("GET", "/app.css") => Reply::ok("text/css; charset=utf-8", STYLE),
            ("POST", p) if p.starts_with("/api/") => {
                if !self.origin_ok(req.origin) {
                    return Reply::error(403, "cross-origin request refused");
                }
                if !req
                    .content_type
                    .is_some_and(|c| c.trim().starts_with("application/json"))
                {
                    return Reply::error(415, "send JSON");
                }
                if !req
                    .token
                    .is_some_and(|t| same(t.as_bytes(), self.token.as_bytes()))
                {
                    return Reply::error(403, "missing or wrong session token; reload the page");
                }
                match api(&p[5..], body) {
                    Ok(v) => Reply::json(200, &v),
                    Err(e) => Reply::error(400, &e.to_string()),
                }
            }
            ("GET", _) | ("POST", _) => Reply::error(404, "not found"),
            _ => Reply::error(405, "method not allowed"),
        }
    }
}

/// Compare without stopping at the first difference.
fn same(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len() && a.iter().zip(b).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

fn parse<T: DeserializeOwned>(body: &[u8]) -> Result<T> {
    serde_json::from_slice(body).map_err(|e| Error::new(format!("bad request: {e}")))
}

fn api(name: &str, body: &[u8]) -> Result<Value> {
    match name {
        "verify" => verify(parse(body)?),
        "fingerprint" => fingerprint(parse(body)?),
        "mark" => mark(parse(body)?),
        "plan" => plan(parse(body)?),
        "keygen" => Ok(json!({ "key": new_key_hex()?.as_str() })),
        "demo" => demo(),
        _ => bail!("unknown API call {name:?}"),
    }
}

/// A file chosen in the page: its name and its bytes, base64-encoded.
#[derive(Deserialize)]
pub struct FileIn {
    pub name: String,
    pub data: String,
}

impl FileIn {
    fn bytes(&self) -> Result<Vec<u8>> {
        B64.decode(self.data.as_bytes())
            .map_err(|_| Error::new(format!("{}: not valid base64", self.label())))
    }

    /// The file name as it appears in reports: no folders, no control characters.
    fn label(&self) -> String {
        let base = self.name.rsplit(['/', '\\']).next().unwrap_or("");
        let s: String = base.chars().filter(|c| !c.is_control()).take(120).collect();
        if s.trim().is_empty() {
            "file".into()
        } else {
            s
        }
    }

    /// Hash the file, record it as an input of the report and return its bytes.
    fn record(&self, role: &str, inputs: &mut Vec<InputFile>) -> Result<Vec<u8>> {
        let b = self.bytes()?;
        inputs.push(InputFile {
            role: role.into(),
            path: self.label(),
            sha256: report::sha256_bytes(&b),
        });
        Ok(b)
    }

    fn npy(&self, role: &str, inputs: &mut Vec<InputFile>) -> Result<Array> {
        let b = self.record(role, inputs)?;
        read_npy(b.as_slice()).map_err(|e| Error::new(format!("{}: {e}", self.label())))
    }

    fn labels(&self, role: &str, inputs: &mut Vec<InputFile>) -> Result<Vec<i64>> {
        self.npy(role, inputs)?
            .labels()
            .map_err(|e| Error::new(format!("{}: {e}", self.label())))
    }
}

fn default_alpha() -> f64 {
    0.01
}

fn default_null() -> String {
    "max".into()
}

fn default_min_agree() -> f64 {
    0.5
}

#[derive(Deserialize)]
pub struct VerifyReq {
    pub triggers: FileIn,
    pub suspect: FileIn,
    #[serde(default)]
    pub references: Vec<FileIn>,
    pub num_classes: usize,
    #[serde(default = "default_null")]
    pub null: String,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
}

#[derive(Deserialize)]
pub struct FingerprintReq {
    pub method: String,
    pub owner: FileIn,
    pub suspect: FileIn,
    #[serde(default)]
    pub select: Vec<FileIn>,
    #[serde(default)]
    pub references: Vec<FileIn>,
    pub labels: Option<FileIn>,
    #[serde(default = "default_min_agree")]
    pub min_agree: f64,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
}

#[derive(Deserialize)]
pub struct MarkReq {
    pub key: FileIn,
    pub inputs: FileIn,
    pub probs: FileIn,
    pub rate: f64,
    pub max_rate: f64,
    pub dominant: f64,
    pub mode: String,
    pub quantize: u32,
    /// Only rebuild the trigger set (the `triggers` command), do not return answers.
    #[serde(default)]
    pub rebuild: bool,
}

#[derive(Deserialize)]
pub struct PlanReq {
    pub power: Option<f64>,
    pub hit_rate: f64,
    pub null_rate: f64,
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    pub mark_rate: Option<f64>,
}

/// The command line that reproduces a check on the same files.
fn command(args: &[String]) -> String {
    args.iter()
        .map(|a| shell_quote(a))
        .collect::<Vec<_>>()
        .join(" ")
}

fn evidence_reply(ev: crate::Evidence, inputs: Vec<InputFile>, args: &[String]) -> Result<Value> {
    let extra = report::extra_limits(&ev.check);
    let rec = report::build_from(ev, inputs, &command(args), &extra);
    let text = serde_json::to_string_pretty(&rec).map_err(|e| Error::new(e.to_string()))? + "\n";
    Ok(json!({
        "report": rec,
        "json": text,
        "markdown": report::to_markdown(&rec),
    }))
}

fn s(x: impl ToString) -> String {
    x.to_string()
}

pub fn verify(r: VerifyReq) -> Result<Value> {
    let mut inputs = Vec::new();
    let tb = r.triggers.record("triggers", &mut inputs)?;
    let planted = read_npz(Cursor::new(tb), &["planted"])
        .map_err(|e| Error::new(format!("{}: {e}", r.triggers.label())))?
        .remove(0)
        .class_labels(r.num_classes)?;
    let sus = r
        .suspect
        .npy("suspect answers", &mut inputs)?
        .class_labels(r.num_classes)?;
    let mut refs = Vec::new();
    for (i, f) in r.references.iter().enumerate() {
        refs.push(
            f.npy(&format!("reference {}", i + 1), &mut inputs)?
                .class_labels(r.num_classes)?,
        );
    }
    let null: Null = r.null.parse()?;
    let ev = verify_watermark(&sus, &planted, r.num_classes, &refs, r.alpha, null)?;
    let mut args = vec![
        s("distill-trace"),
        s("verify"),
        s("--triggers"),
        r.triggers.label(),
        s("--suspect"),
        r.suspect.label(),
    ];
    if !r.references.is_empty() {
        args.push(s("--reference"));
        args.extend(r.references.iter().map(FileIn::label));
    }
    args.extend([
        s("--num-classes"),
        s(r.num_classes),
        s("--null"),
        r.null.clone(),
        s("--alpha"),
        s(r.alpha),
    ]);
    evidence_reply(ev, inputs, &args)
}

pub fn fingerprint(r: FingerprintReq) -> Result<Value> {
    let mut inputs = Vec::new();
    let o = r.owner.labels("owner answers", &mut inputs)?;
    let sus = r.suspect.labels("suspect answers", &mut inputs)?;
    let mut args = vec![
        s("distill-trace"),
        s("fingerprint"),
        s("--method"),
        r.method.clone(),
        s("--owner"),
        r.owner.label(),
        s("--suspect"),
        r.suspect.label(),
    ];
    let ev = match r.method.as_str() {
        "shared-errors" => {
            let Some(t) = &r.labels else {
                bail!("shared errors needs the true labels")
            };
            let truth = t.labels("true labels", &mut inputs)?;
            let mut refs = Vec::new();
            for (i, f) in r.references.iter().enumerate() {
                refs.push(f.labels(&format!("reference {}", i + 1), &mut inputs)?);
            }
            args.extend([s("--labels"), t.label()]);
            fingerprint::shared_errors(&o, &sus, &refs, &truth, r.alpha)?
        }
        "idiosyncrasy" => {
            if r.select.is_empty() || r.references.is_empty() {
                bail!("idiosyncrasy needs selection and reference model answers");
            }
            let mut sel = Vec::new();
            for (i, f) in r.select.iter().enumerate() {
                sel.push(f.labels(&format!("selection ref {}", i + 1), &mut inputs)?);
            }
            let mut refs = Vec::new();
            for (i, f) in r.references.iter().enumerate() {
                refs.push(f.labels(&format!("reference {}", i + 1), &mut inputs)?);
            }
            args.push(s("--select"));
            args.extend(r.select.iter().map(FileIn::label));
            args.extend([s("--min-agree"), s(r.min_agree)]);
            fingerprint::idiosyncrasy(&o, &sus, &sel, &refs, r.alpha, r.min_agree)?
        }
        m => bail!("method must be 'idiosyncrasy' or 'shared-errors', got {m:?}"),
    };
    if !r.references.is_empty() {
        args.push(s("--reference"));
        args.extend(r.references.iter().map(FileIn::label));
    }
    args.extend([s("--alpha"), s(r.alpha)]);
    evidence_reply(ev, inputs, &args)
}

pub fn mark(r: MarkReq) -> Result<Value> {
    let raw = zeroize::Zeroizing::new(r.key.bytes()?);
    let text = std::str::from_utf8(&raw)
        .map_err(|_| Error::new(format!("{}: key file must contain hex", r.key.label())))?;
    let key = parse_key(text).map_err(|e| Error::new(format!("{}: {e}", r.key.label())))?;
    let mut ignored = Vec::new();
    let x = r.inputs.npy("inputs", &mut ignored)?;
    let p = r.probs.npy("probabilities", &mut ignored)?;
    let mode: Mode = r.mode.parse()?;
    let cfg = Config {
        rate: r.rate,
        max_rate: r.max_rate,
        dominant: r.dominant,
        mode,
        quantize: (r.quantize > 0).then_some(r.quantize),
    };
    let sess = mark_arrays(&key, x, p, cfg)?;
    let arrays = trigger_arrays(&sess);
    let named: Vec<(&str, &Array)> = arrays.iter().map(|(n, a)| (*n, a)).collect();
    let trig = npz_bytes(&named)?;
    let table: Vec<Value> = sess
        .wm
        .triggers()
        .iter()
        .map(|t| json!({ "index": t.index, "true": t.true_label, "planted": t.planted_label }))
        .collect();
    let (n, k) = (sess.inputs.shape[0], sess.num_classes());
    let answers = if r.rebuild {
        Value::Null
    } else {
        Value::String(B64.encode(npy_bytes(&Array::f64(vec![n, k], sess.answers.clone()))?))
    };
    let mut args = vec![
        s("distill-trace"),
        s(if r.rebuild { "triggers" } else { "mark" }),
        s("--key"),
        r.key.label(),
        s("--inputs"),
        r.inputs.label(),
        s("--probs"),
        r.probs.label(),
        s("--rate"),
        s(r.rate),
        s("--max-rate"),
        s(r.max_rate),
        s("--mode"),
        r.mode.clone(),
    ];
    if mode == Mode::Dominant {
        args.extend([s("--dominant"), s(r.dominant)]);
    }
    args.extend([s("--quantize"), s(r.quantize)]);
    if r.rebuild {
        args.extend([s("--out"), s("triggers.npz")]);
    } else {
        args.extend([
            s("--out"),
            s("answers.npy"),
            s("--triggers"),
            s("triggers.npz"),
        ]);
    }
    Ok(json!({
        "answered": sess.wm.n_answered(),
        "marked": sess.wm.n_marked(),
        "label_error_rate": sess.wm.label_error_rate(),
        "num_classes": k,
        "triggers": table,
        "triggers_npz": B64.encode(trig),
        "answers_npy": answers,
        "command": command(&args),
    }))
}

pub fn plan(r: PlanReq) -> Result<Value> {
    if r.mark_rate.is_some_and(|m| !(m > 0.0 && m <= 1.0)) {
        bail!("mark rate must lie in (0,1]");
    }
    let power = r.power.unwrap_or(0.8);
    let plan = trigger_plan(r.hit_rate, r.null_rate, r.alpha, power, 100_000)?;
    let n = plan.map(|p| p.0);
    let queries = match (n, r.mark_rate) {
        (Some(n), Some(m)) if m > 0.0 => Some((n as f64 / m).ceil()),
        _ => None,
    };
    Ok(json!({ "triggers": n,"critical":plan.map(|p|p.1),"power":power, "queries": queries }))
}

/// The demo case, as the files an owner would have.
pub fn demo() -> Result<Value> {
    let mut files = serde_json::Map::new();
    for (name, data) in DEMO_FILES {
        files.insert(name.to_string(), Value::String(B64.encode(data)));
    }
    let mut log = read_npz(Cursor::new(DEMO_LOG), &["x", "p"])?;
    let p = log.pop().expect("two arrays");
    let px = log.pop().expect("two arrays");
    let x = Array::f64(
        px.shape.clone(),
        px.as_f64()
            .iter()
            .map(|&v| f64::from(v as f32 / 255.0f32))
            .collect(),
    );
    files.insert(
        "log_x.npy".into(),
        Value::String(B64.encode(npy_bytes(&x)?)),
    );
    files.insert(
        "log_p.npy".into(),
        Value::String(B64.encode(npy_bytes(&p)?)),
    );
    Ok(json!({ "files": files, "num_classes": 10, "rate": 0.05, "mode": "swap" }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn file(name: &str, data: &[u8]) -> FileIn {
        FileIn {
            name: name.into(),
            data: B64.encode(data),
        }
    }

    fn demo_file(name: &str) -> FileIn {
        let d = demo().unwrap();
        FileIn {
            name: name.into(),
            data: d["files"][name].as_str().unwrap().to_string(),
        }
    }

    fn get<'a>(app: &App, url: &'a str, host: &'a str) -> Incoming<'a> {
        let _ = app;
        Incoming {
            method: "GET",
            url,
            host: Some(host),
            origin: None,
            content_type: None,
            token: None,
        }
    }

    fn verify_demo(suspect: &str) -> Value {
        verify(VerifyReq {
            triggers: demo_file("triggers.npz"),
            suspect: demo_file(suspect),
            references: (0..6)
                .map(|i| demo_file(&format!("ref_cnn{i}.npy")))
                .collect(),
            num_classes: 10,
            null: "max".into(),
            alpha: 0.01,
        })
        .unwrap()
    }

    #[test]
    fn demo_copy_is_caught_and_innocent_is_not() {
        let copy = verify_demo("suspect_copy.npy");
        assert_eq!(copy["report"]["evidence"]["positive"], true);
        assert_eq!(copy["report"]["evidence"]["n_probes"], 18);
        let inn = verify_demo("suspect_innocent.npy");
        assert_eq!(inn["report"]["evidence"]["positive"], false);
        let cmd = copy["report"]["reproduce"].as_str().unwrap();
        assert!(cmd.starts_with("distill-trace verify --triggers triggers.npz --suspect suspect_copy.npy --reference ref_cnn0.npy"));
        assert!(copy["markdown"]
            .as_str()
            .unwrap()
            .contains("What this does not show"));
    }

    #[test]
    fn demo_log_rebuilds_the_shipped_trigger_set() {
        let r = mark(MarkReq {
            key: demo_file("owner.key"),
            inputs: demo_file("log_x.npy"),
            probs: demo_file("log_p.npy"),
            rate: 0.05,
            max_rate: 0.10,
            dominant: 0.9,
            mode: "swap".into(),
            quantize: 255,
            rebuild: true,
        })
        .unwrap();
        assert!(r["answers_npy"].is_null());
        let ours = B64.decode(r["triggers_npz"].as_str().unwrap()).unwrap();
        let shipped = DEMO_FILES[1].1;
        for name in ["planted", "index", "true", "digest"] {
            let a = read_npz(Cursor::new(&ours), &[name]).unwrap();
            let b = read_npz(Cursor::new(shipped), &[name]).unwrap();
            assert_eq!(a[0].shape, b[0].shape);
            assert_eq!(a[0].as_f64(), b[0].as_f64(), "{name}");
        }
        assert_eq!(r["triggers"].as_array().unwrap().len(), 18);
    }

    #[test]
    fn mark_returns_answers_and_refuses_short_keys() {
        let mut req = MarkReq {
            key: demo_file("owner.key"),
            inputs: demo_file("log_x.npy"),
            probs: demo_file("log_p.npy"),
            rate: 0.05,
            max_rate: 0.10,
            dominant: 0.9,
            mode: "dominant".into(),
            quantize: 255,
            rebuild: false,
        };
        let r = mark(req).unwrap();
        let ans = B64.decode(r["answers_npy"].as_str().unwrap()).unwrap();
        assert_eq!(read_npy(ans.as_slice()).unwrap().shape, vec![500, 10]);
        assert!(r["command"].as_str().unwrap().contains("--dominant 0.9"));
        req = MarkReq {
            key: file("k.key", b"abcd\n"),
            inputs: demo_file("log_x.npy"),
            probs: demo_file("log_p.npy"),
            rate: 0.05,
            max_rate: 0.10,
            dominant: 0.9,
            mode: "swap".into(),
            quantize: 255,
            rebuild: true,
        };
        assert!(mark(req).unwrap_err().to_string().contains("shorter"));
    }

    #[test]
    fn plan_matches_the_command_line() {
        let request: PlanReq =
            serde_json::from_str(r#"{"hit_rate":0.3,"null_rate":0.1111111111111111,"power":0.95}"#)
                .unwrap();
        let response = plan(request).unwrap();
        assert_eq!(response["triggers"], 69);
        assert_eq!(response["critical"], 15);
        let r = plan(PlanReq {
            power: None,
            hit_rate: 0.3,
            null_rate: 1.0 / 9.0,
            alpha: 0.01,
            mark_rate: Some(0.05),
        })
        .unwrap();
        let n = r["triggers"].as_u64().unwrap();
        assert_eq!(
            Some(n),
            crate::verify::triggers_needed(0.3, 1.0 / 9.0, 0.01, 100_000)
        );
        assert_eq!(r["queries"].as_f64().unwrap(), (n as f64 / 0.05).ceil());
        assert!(plan(PlanReq {
            power: None,
            hit_rate: 2.0,
            null_rate: 0.1,
            alpha: 0.01,
            mark_rate: None
        })
        .is_err());
    }

    #[test]
    fn file_names_lose_folders_and_control_characters() {
        assert_eq!(file("C:\\x\\y\\a.npy", b"").label(), "a.npy");
        assert_eq!(file("/etc/b\n.npy", b"").label(), "b.npy");
        assert_eq!(file("", b"").label(), "file");
    }

    #[test]
    fn requests_from_other_sites_are_refused() {
        let app = App::new(8123).unwrap();
        assert_eq!(
            app.answer(&get(&app, "/", "127.0.0.1:8123"), b"").status,
            200
        );
        assert_eq!(
            app.answer(&get(&app, "/", "localhost:8123"), b"").status,
            200
        );
        // DNS rebinding: an attacker's name pointing at 127.0.0.1
        assert_eq!(
            app.answer(&get(&app, "/", "evil.example:8123"), b"").status,
            403
        );
        assert_eq!(
            app.answer(&get(&app, "/nope", "127.0.0.1:8123"), b"")
                .status,
            404
        );
        let token = app.token().to_string();
        let post =
            |origin: Option<&'static str>, ctype: Option<&'static str>, tok: Option<&str>| {
                let req = Incoming {
                    method: "POST",
                    url: "/api/plan",
                    host: Some("127.0.0.1:8123"),
                    origin,
                    content_type: ctype,
                    token: tok,
                };
                app.answer(&req, br#"{"hit_rate":0.3,"null_rate":0.1}"#)
                    .status
            };
        assert_eq!(post(None, Some("application/json"), Some(&token)), 200);
        assert_eq!(
            post(
                Some("http://127.0.0.1:8123"),
                Some("application/json"),
                Some(&token)
            ),
            200
        );
        assert_eq!(
            post(
                Some("https://evil.example"),
                Some("application/json"),
                Some(&token)
            ),
            403
        );
        assert_eq!(post(None, Some("text/plain"), Some(&token)), 415);
        assert_eq!(post(None, Some("application/json"), None), 403);
        assert_eq!(post(None, Some("application/json"), Some("0000")), 403);
    }

    #[test]
    fn page_carries_the_token_and_strict_headers() {
        let app = App::new(9000).unwrap();
        let r = app.answer(&get(&app, "/", "127.0.0.1:9000"), b"");
        let html = String::from_utf8(r.body.clone()).unwrap();
        assert!(html.contains(app.token()));
        assert!(!html.contains("{{"));
        let resp = r.into_response();
        let has = |name: &str| {
            resp.headers()
                .iter()
                .any(|h| h.field.as_str().as_str().eq_ignore_ascii_case(name))
        };
        assert!(has("Content-Security-Policy") && has("X-Content-Type-Options"));
    }
}
