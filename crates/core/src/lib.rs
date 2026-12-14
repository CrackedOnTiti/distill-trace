//! distill-trace: provenance checks for models copied through a prediction API.
//!
//! * [`watermark`]: keyed wrapper that plants wrong labels on a secret share of queries
//! * [`verify`]: exact test of whether a suspect learned the planted labels
//! * [`fingerprint`]: checks that need no preparation, calibrated on reference models
//! * [`report`]: evidence reports with input hashes, limits and a reproduce line
//! * `cli` (feature `cli`): the `distill-trace` command line, shared by the binary and
//!   the Python package
//! * `serve` (feature `cli`): the same checks in a local web page (`distill-trace serve`)

pub mod digest;
pub mod error;
pub mod evidence;
pub mod fingerprint;
pub mod report;
pub mod stats;
pub mod verify;
pub mod watermark;

#[cfg(feature = "cli")]
pub mod cli;
#[cfg(feature = "cli")]
pub mod npy;
#[cfg(feature = "cli")]
pub mod serve;

pub use error::{Error, Result};
pub use evidence::Evidence;
pub use verify::Null;
pub use watermark::{Config, Mode, Trigger, Watermark};
