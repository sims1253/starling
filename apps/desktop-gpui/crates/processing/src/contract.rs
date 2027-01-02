//! Shared deterministic transform records (`Snippet`).

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Snippet {
    pub spoken: String,
    pub expansion: String,
}
