import json
import os

import numpy as np
import pytest

from distill_trace.cli import main


@pytest.fixture
def api_log(tmp_path):
    rng = np.random.default_rng(0)
    x = rng.random((600, 1, 8, 8)).astype(np.float32)
    p = rng.dirichlet(np.ones(10) * 0.3, size=600)
    np.save(tmp_path / "x.npy", x)
    np.save(tmp_path / "p.npy", p)
    assert main(["keygen", "--out", str(tmp_path / "key")]) == 0
    return tmp_path


def _mark(d, *extra):
    return main(
        [
            "mark",
            "--key",
            str(d / "key"),
            "--inputs",
            str(d / "x.npy"),
            "--probs",
            str(d / "p.npy"),
            "--rate",
            "0.08",
            "--out",
            str(d / "ans.npy"),
            "--triggers",
            str(d / "trig.npz"),
            *extra,
        ]
    )


def test_keygen_file_is_private_and_not_overwritten(api_log):
    if os.name == "posix":  # Windows has no owner-only mode bits; ACLs are left to the user
        assert (api_log / "key").stat().st_mode & 0o077 == 0
    assert main(["keygen", "--out", str(api_log / "key")]) == 2


def test_mark_then_rebuild_gives_same_triggers(api_log):
    d = api_log
    assert _mark(d) == 0
    assert (
        main(
            [
                "triggers",
                "--key",
                str(d / "key"),
                "--inputs",
                str(d / "x.npy"),
                "--probs",
                str(d / "p.npy"),
                "--rate",
                "0.08",
                "--out",
                str(d / "re.npz"),
            ]
        )
        == 0
    )
    a, b = np.load(d / "trig.npz"), np.load(d / "re.npz")
    assert len(a["planted"]) > 10
    assert np.array_equal(a["planted"], b["planted"]) and np.array_equal(a["digest"], b["digest"])


def test_mark_refuses_to_overwrite_its_inputs(api_log):
    d = api_log
    assert (
        main(
            [
                "mark",
                "--key",
                str(d / "key"),
                "--inputs",
                str(d / "x.npy"),
                "--probs",
                str(d / "p.npy"),
                "--out",
                str(d / "p.npy"),
                "--triggers",
                str(d / "t.npz"),
                "--force",
            ]
        )
        == 2
    )


def test_verify_copy_and_innocent(api_log):
    d = api_log
    _mark(d)
    t = np.load(d / "trig.npz")
    planted, true = t["planted"], t["true"]
    copy = np.where(np.arange(len(planted)) % 2 == 0, planted, true)
    np.save(d / "copy.npy", copy)
    np.save(d / "innocent.npy", true)
    rc = main(
        [
            "verify",
            "--triggers",
            str(d / "trig.npz"),
            "--suspect",
            str(d / "copy.npy"),
            "--reference",
            str(d / "innocent.npy"),
            "--num-classes",
            "10",
            "--json",
            str(d / "ev.json"),
            "--report",
            str(d / "ev.md"),
        ]
    )
    assert rc == 0
    rec = json.loads((d / "ev.json").read_text())
    assert rec["evidence"]["decision"] == "watermark detected"
    roles = {i["role"]: i for i in rec["inputs"]}
    assert len(roles["triggers"]["sha256"]) == 64
    md = (d / "ev.md").read_text()
    assert "What this does not show" in md and "watermark detected" in md
    rc = main(
        [
            "verify",
            "--triggers",
            str(d / "trig.npz"),
            "--suspect",
            str(d / "innocent.npy"),
            "--num-classes",
            "10",
        ]
    )
    assert rc == 1


def test_verify_rejects_length_mismatch(api_log):
    d = api_log
    _mark(d)
    np.save(d / "short.npy", np.zeros(3, dtype=int))
    assert (
        main(
            [
                "verify",
                "--triggers",
                str(d / "trig.npz"),
                "--suspect",
                str(d / "short.npy"),
                "--num-classes",
                "10",
            ]
        )
        == 2
    )


def test_fingerprint_idiosyncrasy_cli(tmp_path):
    rng = np.random.default_rng(1)
    n = 500
    truth = rng.integers(0, 10, n)

    def noisy(seed, rate=0.2):
        r = np.random.default_rng(seed)
        y = truth.copy()
        f = r.random(n) < rate
        y[f] = (y[f] + r.integers(1, 10, f.sum())) % 10
        return y

    owner = noisy(2)
    copy = np.where(rng.random(n) < 0.85, owner, truth)
    files = {"owner": owner, "suspect": copy}
    files.update({f"s{i}": noisy(10 + i) for i in range(4)})
    files.update({f"c{i}": noisy(20 + i) for i in range(4)})
    for k, v in files.items():
        np.save(tmp_path / f"{k}.npy", v)
    rc = main(
        [
            "fingerprint",
            "--owner",
            str(tmp_path / "owner.npy"),
            "--suspect",
            str(tmp_path / "suspect.npy"),
            "--select",
            *[str(tmp_path / f"s{i}.npy") for i in range(4)],
            "--reference",
            *[str(tmp_path / f"c{i}.npy") for i in range(4)],
            "--report",
            str(tmp_path / "fp.md"),
        ]
    )
    assert rc == 0 and "fingerprint match" in (tmp_path / "fp.md").read_text()


def test_plan(capfd):
    assert main(["plan", "--hit-rate", "0.3", "--null-rate", "0.111", "--mark-rate", "0.05"]) == 0
    assert "triggers" in capfd.readouterr().out


def test_serve_is_listed(capfd):
    assert main(["serve", "--help"]) == 0
    out = capfd.readouterr().out
    assert "--port" in out and "--no-open" in out
