# Security

## Reporting a problem

Open a private security advisory on GitHub (Security tab, "Report a vulnerability")
rather than a public issue. Please include the version (`distill-trace --version`) and
the smallest input that shows the problem.

## What the tool does and does not do

- No outbound network access. The CLI and the Python package read the files you name and
  write the files you name; nothing else. There is no telemetry and no update check.
- `distill-trace serve` is the only command that opens a socket. It listens on 127.0.0.1
  (never on other interfaces), serves a page built into the binary, and keeps the files
  chosen in the page in memory: it writes nothing to disk. The page's Content Security
  Policy allows scripts, styles and requests from the server itself only. Every API call
  must carry a random session token that is embedded in the page and changes at each
  start, and a `Host` header naming 127.0.0.1 or localhost, so other web sites open in the
  same browser cannot use the API, including through DNS rebinding. Requests are limited
  to 256 MiB. Other users of the same computer can reach a loopback port: do not run the
  server on a shared machine with keys you need to keep from them.
- No code execution from inputs. `.npy` and `.npz` files are parsed by our own reader,
  which accepts numeric dtypes only and refuses pickled object arrays.
- Output files are never overwritten unless `--force` is given, and a command refuses to
  write over one of its own inputs.
- Keys: `keygen` draws 256 bits from the operating system's generator and writes the file
  with owner-only permissions on Unix (on Windows, protect it with ACLs yourself). Keys
  shorter than 16 bytes are refused. The key is never printed or written to reports, and
  the `Debug` output of the watermark hides it.
- The watermark uses HMAC-SHA-256, so without the key an attacker cannot tell which
  inputs are marked or predict the planted label. Anyone holding the key can, so treat it
  like a signing key.

## Testing

`cargo test --workspace` and `pytest` run on Linux and Windows in CI, together with
`cargo clippy -D warnings`. `cargo audit` and `pip-audit` reported no known
vulnerabilities in the dependency tree at release time (see the release notes for the
exact output).
