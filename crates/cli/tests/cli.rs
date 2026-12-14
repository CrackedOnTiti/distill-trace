//! End-to-end runs of the binary on generated .npy files.

use std::path::Path;
use std::process::Command;

use distill_trace_core::npy::{load_npz, save_npy, Array};

fn bin() -> Command {
    Command::new(env!("CARGO_BIN_EXE_distill-trace"))
}

fn fixture(dir: &Path) {
    let mut s = 7u64;
    let mut next = || {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (s >> 11) as f64 / (1u64 << 53) as f64
    };
    let n = 500;
    let x: Vec<f64> = (0..n * 16).map(|_| next()).collect();
    let mut p = Vec::new();
    for _ in 0..n {
        let row: Vec<f64> = (0..10).map(|_| next().powi(4) + 1e-4).collect();
        let t: f64 = row.iter().sum();
        p.extend(row.iter().map(|v| v / t));
    }
    save_npy(&dir.join("x.npy"), &Array::f64(vec![n, 4, 4], x)).unwrap();
    save_npy(&dir.join("p.npy"), &Array::f64(vec![n, 10], p)).unwrap();
}

fn run(args: &[&str]) -> (i32, String) {
    let out = bin().args(args).output().unwrap();
    (
        out.status.code().unwrap(),
        String::from_utf8_lossy(&out.stdout).to_string() + &String::from_utf8_lossy(&out.stderr),
    )
}

#[test]
fn mark_verify_round_trip() {
    let d = tempfile::tempdir().unwrap();
    let p = |f: &str| d.path().join(f).to_string_lossy().to_string();
    fixture(d.path());
    assert_eq!(run(&["keygen", "--out", &p("key")]).0, 0);
    let (code, out) = run(&[
        "mark",
        "--key",
        &p("key"),
        "--inputs",
        &p("x.npy"),
        "--probs",
        &p("p.npy"),
        "--rate",
        "0.08",
        "--out",
        &p("ans.npy"),
        "--triggers",
        &p("t.npz"),
    ]);
    assert_eq!(code, 0, "{out}");

    let t = load_npz(&d.path().join("t.npz"), &["planted", "true"]).unwrap();
    let planted = t[0].labels().unwrap();
    let truth = t[1].labels().unwrap();
    assert!(planted.len() > 10);
    let copy: Vec<i64> = planted
        .iter()
        .zip(&truth)
        .enumerate()
        .map(|(i, (a, b))| if i % 2 == 0 { *a } else { *b })
        .collect();
    save_npy(
        &d.path().join("copy.npy"),
        &Array::i64(vec![copy.len()], copy),
    )
    .unwrap();
    save_npy(
        &d.path().join("inn.npy"),
        &Array::i64(vec![truth.len()], truth),
    )
    .unwrap();

    let (code, out) = run(&[
        "verify",
        "--triggers",
        &p("t.npz"),
        "--suspect",
        &p("copy.npy"),
        "--reference",
        &p("inn.npy"),
        "--num-classes",
        "10",
        "--report",
        &p("ev.md"),
        "--json",
        &p("ev.json"),
    ]);
    assert_eq!(code, 0, "{out}");
    let md = std::fs::read_to_string(d.path().join("ev.md")).unwrap();
    assert!(md.contains("watermark detected") && md.contains("What this does not show"));
    let (code, _) = run(&[
        "verify",
        "--triggers",
        &p("t.npz"),
        "--suspect",
        &p("inn.npy"),
        "--num-classes",
        "10",
    ]);
    assert_eq!(code, 1);
}

#[test]
fn refuses_to_clobber() {
    let d = tempfile::tempdir().unwrap();
    let p = |f: &str| d.path().join(f).to_string_lossy().to_string();
    fixture(d.path());
    run(&["keygen", "--out", &p("key")]);
    assert_eq!(run(&["keygen", "--out", &p("key")]).0, 2);
    let (code, out) = run(&[
        "mark",
        "--key",
        &p("key"),
        "--inputs",
        &p("x.npy"),
        "--probs",
        &p("p.npy"),
        "--out",
        &p("p.npy"),
        "--triggers",
        &p("t.npz"),
        "--force",
    ]);
    assert_eq!(code, 2);
    assert!(out.contains("refusing to overwrite an input file"));
}

#[test]
fn bad_input_is_an_error_not_a_panic() {
    let d = tempfile::tempdir().unwrap();
    let p = |f: &str| d.path().join(f).to_string_lossy().to_string();
    std::fs::write(d.path().join("junk.npy"), b"not numpy").unwrap();
    std::fs::write(d.path().join("key"), "zz\n").unwrap();
    let (code, out) = run(&[
        "mark",
        "--key",
        &p("key"),
        "--inputs",
        &p("junk.npy"),
        "--probs",
        &p("junk.npy"),
        "--out",
        &p("a.npy"),
        "--triggers",
        &p("t.npz"),
    ]);
    assert_eq!(code, 2);
    assert!(out.starts_with("error:"), "{out}");
}

#[test]
fn plan_prints_a_number() {
    let (code, out) = run(&["plan", "--hit-rate", "0.3", "--null-rate", "0.111"]);
    assert_eq!(code, 0);
    assert!(out.contains("triggers"));
}

#[test]
fn fingerprint_report_says_it_is_not_proof() {
    let d = tempfile::tempdir().unwrap();
    let p = |n: &str| d.path().join(n);
    // owner and an exact copy; references agree with the truth except on a few inputs
    let n = 400usize;
    let truth: Vec<i64> = (0..n as i64).map(|i| i % 10).collect();
    let mut owner = truth.clone();
    for i in (0..n).step_by(9) {
        owner[i] = (owner[i] + 1) % 10;
    }
    let mut refs = Vec::new();
    for r in 0..4usize {
        let mut v = truth.clone();
        for i in ((r + 3)..n).step_by(13) {
            v[i] = (v[i] + 2) % 10;
        }
        refs.push(v);
    }
    let save =
        |name: &str, v: &[i64]| save_npy(&p(name), &Array::i64(vec![n], v.to_vec())).unwrap();
    save("owner.npy", &owner);
    save("suspect.npy", &owner);
    for (i, r) in refs.iter().enumerate() {
        save(&format!("r{i}.npy"), r);
    }
    let s = |name: &str| p(name).to_string_lossy().to_string();
    let (code, out) = run(&[
        "fingerprint",
        "--owner",
        &s("owner.npy"),
        "--suspect",
        &s("suspect.npy"),
        "--select",
        &s("r0.npy"),
        &s("r1.npy"),
        "--reference",
        &s("r2.npy"),
        &s("r3.npy"),
        "--report",
        &s("fp.md"),
    ]);
    assert_eq!(code, 0, "{out}");
    let md = std::fs::read_to_string(p("fp.md")).unwrap();
    assert!(md.contains("measures similarity, not copying"));
}

fn http(addr: &str, req: &str) -> String {
    use std::io::{Read, Write};
    let mut s = std::net::TcpStream::connect(addr).unwrap();
    s.set_read_timeout(Some(std::time::Duration::from_secs(10)))
        .unwrap();
    s.write_all(req.as_bytes()).unwrap();
    let mut out = String::new();
    s.read_to_string(&mut out).unwrap();
    out
}

#[test]
fn serve_answers_the_page_and_guards_the_api() {
    use std::io::BufRead;
    let mut child = bin()
        .args(["serve", "--port", "0", "--no-open"])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut line = String::new();
    std::io::BufReader::new(child.stdout.take().unwrap())
        .read_line(&mut line)
        .unwrap();
    let addr = line
        .split("http://")
        .nth(1)
        .and_then(|r| r.split('/').next())
        .unwrap_or_else(|| panic!("no address in {line:?}"))
        .to_string();

    let page = http(
        &addr,
        &format!("GET / HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"),
    );
    assert!(page.starts_with("HTTP/1.1 200"), "{page}");
    assert!(page.contains("Content-Security-Policy: default-src 'none'"));
    let token = page
        .split("name=\"dt-token\" content=\"")
        .nth(1)
        .and_then(|r| r.split('"').next())
        .unwrap()
        .to_string();
    assert_eq!(token.len(), 32);

    let body = r#"{"hit_rate":0.3,"null_rate":0.111}"#;
    let post = |host: &str, tok: &str| {
        http(
            &addr,
            &format!(
                "POST /api/plan HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n\
                 X-Distill-Trace-Token: {tok}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            ),
        )
    };
    let ok = post(&addr, &token);
    assert!(
        ok.starts_with("HTTP/1.1 200") && ok.contains("\"triggers\":"),
        "{ok}"
    );
    assert!(post(&addr, "wrong").starts_with("HTTP/1.1 403"));
    let port = addr.rsplit(':').next().unwrap();
    assert!(post(&format!("attacker.example:{port}"), &token).starts_with("HTTP/1.1 403"));
    let _ = child.kill();
    let _ = child.wait();
}
