//! Deterministic Weight-Space Programming (WSP) JSON edit engine for `NocsPoseNet`.
//!
//! Supports `scale`, `add`, `bias_add`, `channel_scale`, `head_scale`, `qk_temp_scale`, and `widen`
//! (schema `autorig-dino.wsp-edit.v1`).

mod apply;
mod spec;

pub use apply::{apply_wsp_script, apply_wsp_to_checkpoint_file};
pub use spec::{
    RAW_CHANNEL_NAMES, WSP_SCHEMA_VERSION, WspAppliedEdit, WspApplyReport, WspSkippedEdit,
    WspTensorChange, file_sha256, load_wsp_script, state_dict_sha256,
};
