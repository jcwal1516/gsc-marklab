# Reviewed dependency advisories

`deny.toml` ignores three RustSec maintenance notices on transitive dependencies. None reports a
vulnerability. Every exception expires on 2027-01-15: review the resolved dependency graph then,
and remove or renew it. Last reviews: the dependency graph on 2026-08-22, the `wsi-rs` path on
2026-10-30 and the `chrono` paths on 2026-12-12.

| Advisory | Dependency path | Why it is accepted |
|---|---|---|
| RUSTSEC-2026-0543 (`chrono` 0.4.44, unmaintained) | Arrow, Parquet and the optional `wsi-rs` DICOM reader | Marklab does not call `chrono` directly. Only this notice is excepted. |
| RUSTSEC-2021-0153 (`encoding` 0.2.33, unmaintained) | `marklab -> wsi-rs 0.9.0 -> dicom-* 0.9.1 -> encoding` | Reached only through the opt-in `wsi` feature. Slide reads are size-limited before decoding, and corrupt input returns an error. |
| RUSTSEC-2024-0436 (`paste` 1.0.15, unmaintained) | `marklab -> statrs 0.18.0 -> nalgebra 0.33.3 -> simba 0.9.1 -> paste` | Compile-time macro crate with no safe upgrade and no direct use. Remove the exception when `simba` drops `paste`. |
