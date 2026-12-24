//! Processing provider contract for text cleanup.

use starling_dictation::client::CancelToken;

use crate::contract::{Failure, ProviderDecl, TransformRequest};

/// The model step of the cleanup pipeline.
pub trait Provider: Send + Sync {
    fn declaration(&self) -> &ProviderDecl;

    /// Runs the model on `request.input`. Streams text deltas through
    /// `on_delta` when the provider can; returns the complete output.
    fn run(
        &self,
        request: &TransformRequest,
        on_delta: &mut dyn FnMut(&str),
        cancel: &CancelToken,
    ) -> Result<String, Failure>;
}
