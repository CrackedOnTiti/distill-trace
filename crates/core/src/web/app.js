// distill-trace web page. Plain script, no dependencies, nothing loaded from the internet.
"use strict";

const TOKEN = document.querySelector('meta[name="dt-token"]').content;
const $ = (sel, root = document) => root.querySelector(sel);
const $$ = (sel, root = document) => Array.from(root.querySelectorAll(sel));

// ---------- small helpers ----------

function fill(node, ...kids) {
  node.replaceChildren(...kids.flat().filter((k) => k != null));
}

function el(tag, attrs = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") e.className = v;
    else if (k === "text") e.textContent = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else e.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}

const SVGNS = "http://www.w3.org/2000/svg";
function svg(tag, attrs = {}, ...kids) {
  const e = document.createElementNS(SVGNS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  for (const k of kids.flat()) if (k != null) e.append(k.nodeType ? k : document.createTextNode(String(k)));
  return e;
}

function icon(kind) {
  const s = svg("svg", { viewBox: "0 0 24 24", "aria-hidden": "true" });
  const p = { fill: "none", stroke: "currentColor", "stroke-width": "2", "stroke-linecap": "round", "stroke-linejoin": "round" };
  if (kind === "pos") {
    s.append(svg("path", { ...p, d: "M12 2.8 4.5 5.6v5.6c0 4.7 3.2 8.6 7.5 10 4.3-1.4 7.5-5.3 7.5-10V5.6z" }), svg("path", { ...p, d: "m8.6 12 2.4 2.4 4.6-4.8" }));
  } else if (kind === "neg") {
    s.append(svg("circle", { ...p, cx: "12", cy: "12", r: "9" }), svg("path", { ...p, d: "M8 12h8" }));
  } else if (kind === "up") {
    s.append(svg("path", { ...p, d: "M12 16V4m0 0L7.5 8.5M12 4l4.5 4.5M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3" }));
  }
  return s;
}

function toast(msg) {
  const t = $(".toast");
  t.textContent = msg;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => (t.hidden = true), 2600);
}

function b64FromBytes(bytes) {
  let s = "";
  for (let i = 0; i < bytes.length; i += 0x8000) s += String.fromCharCode.apply(null, bytes.subarray(i, i + 0x8000));
  return btoa(s);
}

function bytesFromB64(b64) {
  const s = atob(b64);
  const out = new Uint8Array(s.length);
  for (let i = 0; i < s.length; i++) out[i] = s.charCodeAt(i);
  return out;
}

async function sha256(bytes) {
  if (!crypto.subtle) return "";
  const h = new Uint8Array(await crypto.subtle.digest("SHA-256", bytes));
  return Array.from(h, (b) => b.toString(16).padStart(2, "0")).join("");
}

function size(n) {
  if (n < 1024) return `${n} B`;
  if (n < 1 << 20) return `${(n / 1024).toFixed(1)} KB`;
  return `${(n / (1 << 20)).toFixed(1)} MB`;
}

function pct(x, d = 1) {
  return `${(100 * x).toFixed(d)}%`;
}

function fmtP(p) {
  if (p === 0) return "< 1e-300";
  if (p < 1e-3) {
    const [m, e] = p.toExponential(2).split("e");
    return `${m}×10${sup(e)}`;
  }
  return p.toFixed(4);
}

function sup(e) {
  const map = { "-": "⁻", "+": "", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
  return String(e).split("").map((c) => map[c] ?? c).join("");
}

function download(name, data, type) {
  const blob = data instanceof Blob ? data : new Blob([data], { type });
  const url = URL.createObjectURL(blob);
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 2000);
}

async function api(name, body = {}) {
  let res;
  try {
    res = await fetch(`/api/${name}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Distill-Trace-Token": TOKEN },
      body: JSON.stringify(body),
    });
  } catch {
    throw new Error("The local server is not answering. Is `distill-trace serve` still running?");
  }
  let data;
  try {
    data = await res.json();
  } catch {
    throw new Error(`The server answered ${res.status} without a result.`);
  }
  if (!res.ok) throw new Error(data.error || `request failed (${res.status})`);
  return data;
}

// ---------- file slots ----------

class Slot {
  constructor(root) {
    this.root = root;
    this.name = root.dataset.slot;
    this.multiple = root.hasAttribute("data-multiple");
    this.files = [];
    this.input = el("input", { type: "file", accept: root.dataset.accept || "", multiple: this.multiple, hidden: true });
    this.input.addEventListener("change", () => {
      this.addFiles(this.input.files);
      this.input.value = "";
    });
    this.list = el("div", { class: "files" });
    this.drop = el(
      "div",
      { class: "drop", tabindex: "0", role: "button" },
      icon("up"),
      el("span", { text: this.multiple ? "Drop files or click to choose" : "Drop a file or click to choose" })
    );
    this.drop.addEventListener("click", () => this.input.click());
    this.drop.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        this.input.click();
      }
    });
    for (const ev of ["dragenter", "dragover"])
      this.drop.addEventListener(ev, (e) => {
        e.preventDefault();
        this.drop.classList.add("over");
      });
    for (const ev of ["dragleave", "drop"]) this.drop.addEventListener(ev, () => this.drop.classList.remove("over"));
    this.drop.addEventListener("drop", (e) => {
      e.preventDefault();
      this.addFiles(e.dataTransfer.files);
    });
    root.append(this.list, this.drop, this.input);
  }

  async addFiles(fileList) {
    for (const f of Array.from(fileList)) {
      const bytes = new Uint8Array(await f.arrayBuffer());
      await this.add({ name: f.name, bytes });
      if (!this.multiple) break;
    }
  }

  async add({ name, bytes }) {
    const item = { name, size: bytes.length, data: b64FromBytes(bytes), sha: await sha256(bytes) };
    if (this.multiple) this.files.push(item);
    else this.files = [item];
    this.render();
  }

  addB64(name, b64) {
    return this.add({ name, bytes: bytesFromB64(b64) });
  }

  clear() {
    this.files = [];
    this.render();
  }

  render() {
    fill(this.list, 
      ...this.files.map((f, i) =>
        el(
          "div",
          { class: "file" },
          el("span", { class: "fn", title: f.name, text: f.name }),
          el("span", { class: "meta", text: `${size(f.size)}${f.sha ? " · sha256 " + f.sha.slice(0, 12) : ""}` }),
          el("button", {
            type: "button",
            class: "x",
            title: "Remove",
            "aria-label": `Remove ${f.name}`,
            text: "×",
            onclick: () => {
              this.files.splice(i, 1);
              this.render();
            },
          })
        )
      )
    );
    this.root.classList.toggle("filled", this.files.length > 0);
    this.root.classList.remove("bad");
  }

  one() {
    return this.files[0] ? { name: this.files[0].name, data: this.files[0].data } : null;
  }

  all() {
    return this.files.map((f) => ({ name: f.name, data: f.data }));
  }

  need() {
    if (this.files.length) return true;
    this.root.classList.add("bad");
    return false;
  }
}

const slots = {};
for (const form of $$("form[data-form]")) {
  slots[form.dataset.form] = {};
  for (const s of $$(".slot", form)) slots[form.dataset.form][s.dataset.slot] = new Slot(s);
}

function num(form, name) {
  const v = parseFloat(form.elements[name].value);
  return Number.isFinite(v) ? v : null;
}

function radio(form, name) {
  return (form.querySelector(`input[name="${name}"]:checked`) || {}).value;
}

// ---------- tabs ----------

function showTab() {
  const id = (location.hash || "#verify").slice(1);
  const tab = $(`#${CSS.escape(id)}`) ? id : "verify";
  for (const p of $$(".panel")) p.hidden = p.id !== tab;
  for (const a of $$(".side a")) a.classList.toggle("on", a.dataset.tab === tab);
}
window.addEventListener("hashchange", showTab);
showTab();

// ---------- result rendering ----------

function busy(out, msg) {
  fill(out, el("div", { class: "loading" }, el("div", { class: "spin" }), el("span", { text: msg })));
}

function fail(out, err) {
  fill(out, el("div", { class: "error" }, el("b", { text: "The check did not run. " }), err.message));
}

function codeBlock(text) {
  return el(
    "div",
    { class: "code" },
    text,
    el("button", {
      type: "button",
      class: "ghost",
      text: "Copy",
      onclick: async () => {
        try {
          await navigator.clipboard.writeText(text);
          toast("Command copied");
        } catch {
          toast("Copy failed: select the text instead");
        }
      },
    })
  );
}

function tile(k, v, s) {
  return el("div", { class: "tile" }, el("div", { class: "k", text: k }), el("div", { class: "v", text: v }), s ? el("div", { class: "s", text: s }) : null);
}

function verdictText(ev) {
  const wm = ev.check === "watermark";
  if (ev.positive)
    return {
      title: wm ? "Watermark detected" : "Fingerprint match",
      body: wm
        ? "The suspect repeats the labels your API planted far more often than an independent model would. It behaves like a model trained on your API's answers."
        : "The suspect shares your model's unusual answers more often than the reference models. Treat this as a reason to investigate, not as proof of copying.",
    };
  return {
    title: "No conclusion",
    body: wm
      ? "The suspect does not repeat the planted labels more than an independent model would. This does not show it is innocent, only that this test found nothing."
      : "The suspect is not closer to your model than the reference models are. This does not show it is innocent.",
  };
}

// Match-rate chart: references as dots, the null rate as a dashed line, the suspect with its 95% interval.
function rateChart(ev) {
  const W = 640, H = 150, L = 24, R = 24, top = 26, axisY = 112;
  const refs = ev.reference_rates || [];
  const maxV = Math.max(ev.rate_ci95[1], ev.null_rate, ...refs, 0.05);
  const hi = Math.min(1, Math.ceil((maxV + 0.05) * 10) / 10);
  const x = (v) => L + (v / hi) * (W - L - R);
  const g = svg("svg", { viewBox: `0 0 ${W} ${H}`, role: "img", "aria-label": "Match rates" });
  const step = hi <= 0.3 ? 0.05 : hi <= 0.6 ? 0.1 : 0.2;
  for (let t = 0; t <= hi + 1e-9; t += step) {
    g.append(svg("line", { class: "grid", x1: x(t), x2: x(t), y1: top - 6, y2: axisY }));
    g.append(svg("text", { class: "tick", x: x(t), y: axisY + 18, "text-anchor": "middle" }, `${Math.round(t * 100)}%`));
  }
  g.append(svg("line", { class: "axis", x1: L, x2: W - R, y1: axisY, y2: axisY }));
  // references, stacked when they coincide
  const rowY = 98, seen = {};
  for (const r of refs) {
    const key = r.toFixed(3);
    const k = (seen[key] = (seen[key] || 0) + 1) - 1;
    g.append(svg("circle", { class: "refdot", cx: x(r), cy: rowY - k * 8, r: 3.8 }));
  }
  // null
  g.append(svg("line", { class: "null", x1: x(ev.null_rate), x2: x(ev.null_rate), y1: top - 10, y2: axisY }));
  const nx = x(ev.null_rate);
  g.append(svg("text", { class: "null-t", x: nx + 6, y: top - 2, "text-anchor": "start" }, `null ${pct(ev.null_rate)}`));
  // suspect
  const sy = 42;
  g.append(svg("line", { class: "ci", x1: x(ev.rate_ci95[0]), x2: x(ev.rate_ci95[1]), y1: sy, y2: sy }));
  for (const v of ev.rate_ci95) g.append(svg("line", { class: "ci", x1: x(v), x2: x(v), y1: sy - 6, y2: sy + 6 }));
  g.append(svg("circle", { class: "sus", cx: x(ev.rate), cy: sy, r: 7.5 }));
  const right = x(ev.rate) > W * 0.7;
  g.append(
    svg("text", { class: "lab-b", x: x(ev.rate_ci95[right ? 0 : 1]) + (right ? -10 : 10), y: sy + 4, "text-anchor": right ? "end" : "start" }, `suspect ${pct(ev.rate)}`)
  );
  return el(
    "div",
    { class: "card chart" },
    el("h3", { text: "Match rate" }),
    g,
    el(
      "div",
      { class: "legend" },
      el("span", {}, el("i", { class: "l-sus" }), "Suspect, with 95% interval"),
      refs.length ? el("span", {}, el("i", { class: "l-ref" }), `Reference models (${refs.length})`) : null,
      el("span", {}, el("i", { class: "l-null" }), `Null: ${ev.null_source}`)
    )
  );
}

function renderEvidence(out, res) {
  const rep = res.report, ev = rep.evidence;
  const v = verdictText(ev);
  const short = rep.report_id.slice(0, 8);
  const base = `evidence_${rep.check.replace(/[^a-z]+/g, "-")}_${short}`;
  fill(out, 
    el("div", { class: `verdict ${ev.positive ? "pos" : "neg"}` }, icon(ev.positive ? "pos" : "neg"), el("div", {}, el("div", { class: "t", text: v.title }), el("p", { text: v.body }))),
    el(
      "div",
      { class: "tiles" },
      tile("p-value", fmtP(ev.p_value), `threshold ${ev.alpha}`),
      tile("Strength", rep.strength, ev.decision),
      tile("Matches", `${ev.matches} / ${ev.n_probes}`, `${pct(ev.rate)} of probes`),
      tile("95% interval", `${(100 * ev.rate_ci95[0]).toFixed(0)} to ${pct(ev.rate_ci95[1], 0)}`, `null rate ${pct(ev.null_rate)}`)
    ),
    rateChart(ev),
    ev.notes && ev.notes.length ? el("div", { class: "card notes" }, el("h3", { text: "Notes" }), el("ul", {}, ev.notes.map((n) => el("li", { text: n })))) : null,
    el("div", { class: "card limits" }, el("h3", { text: "What this does not show" }), el("ul", {}, rep.limitations.map((l) => el("li", { text: l })))),
    el(
      "div",
      { class: "card" },
      el("h3", { text: "Inputs" }),
      el(
        "table",
        {},
        el("thead", {}, el("tr", {}, el("th", { text: "Role" }), el("th", { text: "File" }), el("th", { text: "SHA-256" }))),
        el("tbody", {}, rep.inputs.map((i) => el("tr", {}, el("td", { text: i.role }), el("td", { text: i.path }), el("td", { class: "mono", text: i.sha256 }))))
      )
    ),
    el("div", { class: "card" }, el("h3", { text: "Reproduce with the command line" }), codeBlock(rep.reproduce)),
    el(
      "div",
      { class: "actions" },
      el("button", { type: "button", class: "primary", text: "Download evidence (JSON)", onclick: () => download(`${base}.json`, res.json, "application/json") }),
      el("button", { type: "button", class: "ghost", text: "Download report (Markdown)", onclick: () => download(`${base}.md`, res.markdown, "text/markdown") }),
      el("span", { class: "meta-line", text: `Report ${rep.report_id} · ${rep.generated_utc} · ${rep.tool}` })
    )
  );
}

// ---------- verify ----------

const verifyForm = $('form[data-form="verify"]');
verifyForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const s = slots.verify;
  const out = $('[data-out="verify"]');
  if (![s.triggers.need(), s.suspect.need()].every(Boolean)) return toast("Choose the trigger set and the suspect's answers");
  const btn = $("button[type=submit]", verifyForm);
  btn.disabled = true;
  busy(out, "Running the exact binomial test…");
  try {
    const res = await api("verify", {
      triggers: s.triggers.one(),
      suspect: s.suspect.one(),
      references: s.references.all(),
      num_classes: num(verifyForm, "num_classes"),
      null: verifyForm.elements.null.value,
      alpha: num(verifyForm, "alpha") ?? 0.01,
    });
    renderEvidence(out, res);
  } catch (err) {
    fail(out, err);
  } finally {
    btn.disabled = false;
  }
});

let demoCache = null;
async function demoFiles() {
  if (!demoCache) demoCache = await api("demo");
  return demoCache;
}

for (const b of $$("[data-demo]")) {
  b.addEventListener("click", async () => {
    try {
      const d = await demoFiles();
      const f = d.files;
      if (b.dataset.demo === "log") {
        const s = slots.watermark;
        const form = $('form[data-form="watermark"]');
        await s.key.addB64("owner.key", f["owner.key"]);
        await s.inputs.addB64("log_x.npy", f["log_x.npy"]);
        await s.probs.addB64("log_p.npy", f["log_p.npy"]);
        form.querySelector('input[name="task"][value="rebuild"]').checked = true;
        form.elements.rate.value = d.rate;
        form.elements.mode.value = d.mode;
        syncWatermark();
        toast("Demo log loaded: the case study's key and 500 logged queries");
        return;
      }
      const s = slots.verify;
      await s.triggers.addB64("triggers.npz", f["triggers.npz"]);
      const who = b.dataset.demo;
      await s.suspect.addB64(`suspect_${who}.npy`, f[`suspect_${who}.npy`]);
      s.references.clear();
      for (let i = 0; i < 6; i++) await s.references.addB64(`ref_cnn${i}.npy`, f[`ref_cnn${i}.npy`]);
      verifyForm.elements.num_classes.value = d.num_classes;
      verifyForm.requestSubmit();
    } catch (err) {
      toast(err.message);
    }
  });
}

// ---------- fingerprint ----------

const fpForm = $('form[data-form="fingerprint"]');
function syncFingerprint() {
  const m = radio(fpForm, "method");
  for (const n of $$("[data-show]", fpForm)) n.hidden = n.dataset.show !== m;
}
fpForm.addEventListener("change", syncFingerprint);
syncFingerprint();

fpForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const s = slots.fingerprint;
  const out = $('[data-out="fingerprint"]');
  const method = radio(fpForm, "method");
  const need = [s.owner.need(), s.suspect.need()];
  if (method === "shared-errors") need.push(s.labels.need());
  else need.push(s.select.need(), s.references.need());
  if (!need.every(Boolean)) return toast("Some required files are missing");
  const btn = $("button[type=submit]", fpForm);
  btn.disabled = true;
  busy(out, "Comparing answers…");
  try {
    const res = await api("fingerprint", {
      method,
      owner: s.owner.one(),
      suspect: s.suspect.one(),
      select: method === "idiosyncrasy" ? s.select.all() : [],
      references: s.references.all(),
      labels: method === "shared-errors" ? s.labels.one() : null,
      min_agree: num(fpForm, "min_agree") ?? 0.5,
      alpha: num(fpForm, "alpha") ?? 0.01,
    });
    renderEvidence(out, res);
  } catch (err) {
    fail(out, err);
  } finally {
    btn.disabled = false;
  }
});

// ---------- watermark ----------

const wmForm = $('form[data-form="watermark"]');
function syncWatermark() {
  const dom = wmForm.elements.mode.value === "dominant";
  for (const n of $$("[data-show-mode]", wmForm)) n.hidden = !dom;
  $("button[type=submit]", wmForm).textContent = radio(wmForm, "task") === "mark" ? "Mark the answers" : "Rebuild the trigger set";
}
wmForm.addEventListener("change", syncWatermark);
syncWatermark();

$('[data-action="keygen"]').addEventListener("click", async () => {
  try {
    const { key } = await api("keygen");
    const text = `${key}\n`;
    await slots.watermark.key.add({ name: "owner.key", bytes: new TextEncoder().encode(text) });
    download("owner.key", text, "text/plain");
    toast("New 256-bit key: saved as owner.key. Keep it secret.");
  } catch (err) {
    toast(err.message);
  }
});

wmForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  const s = slots.watermark;
  const out = $('[data-out="watermark"]');
  if (![s.key.need(), s.inputs.need(), s.probs.need()].every(Boolean)) return toast("Choose the key, the inputs and the probabilities");
  const rebuild = radio(wmForm, "task") === "rebuild";
  const btn = $("button[type=submit]", wmForm);
  btn.disabled = true;
  busy(out, rebuild ? "Replaying the query log through the key…" : "Marking the answers…");
  try {
    const res = await api("mark", {
      key: s.key.one(),
      inputs: s.inputs.one(),
      probs: s.probs.one(),
      rate: num(wmForm, "rate") ?? 0.05,
      max_rate: num(wmForm, "max_rate") ?? 0.1,
      dominant: num(wmForm, "dominant") ?? 0.9,
      mode: wmForm.elements.mode.value,
      quantize: Math.max(0, Math.round(num(wmForm, "quantize") ?? 255)),
      rebuild,
    });
    renderWatermark(out, res, rebuild);
  } catch (err) {
    fail(out, err);
  } finally {
    btn.disabled = false;
  }
});

function renderWatermark(out, res, rebuild) {
  const trig = bytesFromB64(res.triggers_npz);
  const rows = res.triggers.map((t, i) =>
    el(
      "tr",
      {},
      el("td", { class: "num", text: i + 1 }),
      el("td", { class: "num", text: t.index }),
      el("td", {}, el("span", { class: "badge", text: t.true })),
      el("td", {}, el("span", { class: "badge p", text: t.planted }))
    )
  );
  fill(out, 
    el(
      "div",
      { class: "verdict pos" },
      icon("pos"),
      el(
        "div",
        {},
        el("div", { class: "t", text: `${res.triggers.length} triggers ${rebuild ? "rebuilt" : "planted"}` }),
        el("p", {
          text: rebuild
            ? "Replayed with the supplied settings, key, inputs and probabilities. Ask the suspect for labels on these inputs, then verify."
            : "Return the marked answers instead of the raw ones, and keep the trigger set with the key.",
        })
      )
    ),
    el(
      "div",
      { class: "tiles" },
      tile("Queries answered", String(res.answered)),
      tile("Marked", String(res.marked), `${pct(res.marked / Math.max(1, res.answered))} of queries`),
      tile("Labels changed", pct(res.label_error_rate, 2), "cost to honest users"),
      tile("Classes", String(res.num_classes))
    ),
    el(
      "div",
      { class: "card" },
      el("h3", { text: "Trigger set" }),
      el(
        "div",
        { class: "scroll" },
        el(
          "table",
          {},
          el("thead", {}, el("tr", {}, el("th", { text: "#" }), el("th", { text: "Query" }), el("th", { text: "True label" }), el("th", { text: "Planted label" }))),
          el("tbody", {}, rows)
        )
      )
    ),
    el("div", { class: "card" }, el("h3", { text: "Reproduce with the command line" }), codeBlock(res.command)),
    el(
      "div",
      { class: "actions" },
      el("button", {
        type: "button",
        class: "primary",
        text: "Use in Verify",
        onclick: async () => {
          await slots.verify.triggers.add({ name: "triggers.npz", bytes: trig });
          verifyForm.elements.num_classes.value = res.num_classes;
          location.hash = "#verify";
          toast("Trigger set added to Verify");
        },
      }),
      el("button", { type: "button", class: "ghost", text: "Download triggers.npz", onclick: () => download("triggers.npz", new Blob([trig]), "application/octet-stream") }),
      res.answers_npy
        ? el("button", { type: "button", class: "ghost", text: "Download answers.npy", onclick: () => download("answers.npy", new Blob([bytesFromB64(res.answers_npy)]), "application/octet-stream") })
        : null
    )
  );
}

// ---------- plan ----------

const planForm = $('form[data-form="plan"]');
const planOut = $('[data-out="plan"]');
let planTimer = null;

function syncOutputs() {
  for (const o of $$("output[data-for]", planForm)) o.textContent = parseFloat($(`#${o.dataset.for}`).value).toFixed(o.dataset.for === "p-n" ? 3 : 2);
}

async function runPlan() {
  syncOutputs();
  const body = {
    power: num(planForm, "power"),
    hit_rate: num(planForm, "hit_rate"),
    null_rate: num(planForm, "null_rate"),
    alpha: num(planForm, "alpha") ?? 0.01,
    mark_rate: num(planForm, "mark_rate"),
  };
  try {
    if (body.power == null) throw new Error("Enter a target power.");
    const r = await api("plan", body);
    const card = el("div", { class: "card" });
    if (r.triggers == null) {
      card.append(
        el("div", { class: "big", text: "Not reachable" }),
        el("p", { class: "lead", text: "Use a repeat rate above the null. Search limited to 100,000 triggers." })
      );
    } else {
      card.append(
        el("h3", { text: "Triggers needed" }),
        el("div", { class: "big" }, `≈ ${r.triggers}`, el("small", { text: "triggers" })),
        el("p", {
          class: "lead",
          text: `Reject at ${r.critical} or more matches (p < ${body.alpha}). Power at least ${pct(r.power)} for independent triggers with repeat rate ${pct(body.hit_rate)}.`,
        })
      );
      if (r.queries != null)
        card.append(
          el("h3", { text: "Attacker queries" }),
          el("div", { class: "big" }, `≈ ${r.queries.toLocaleString()}`, el("small", { text: "queries" })),
          el("p", { class: "lead", text: `At a mark rate of ${pct(body.mark_rate)}, this is a rounded expectation assuming independent usable marks. Repeats and caps can reduce yield.` })
        );
    }
    const args = ["distill-trace plan", `--power ${body.power}`, `--hit-rate ${body.hit_rate}`, `--null-rate ${body.null_rate}`, `--alpha ${body.alpha}`];
    if (body.mark_rate) args.push(`--mark-rate ${body.mark_rate}`);
    fill(planOut, card, el("div", { class: "card" }, el("h3", { text: "Reproduce with the command line" }), codeBlock(args.join(" "))));
  } catch (err) {
    fail(planOut, err);
  }
}

planForm.addEventListener("input", () => {
  clearTimeout(planTimer);
  planTimer = setTimeout(runPlan, 120);
});
planForm.addEventListener("submit", (e) => e.preventDefault());
runPlan();
