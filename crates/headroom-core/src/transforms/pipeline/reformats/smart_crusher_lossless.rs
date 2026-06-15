//! `SmartCrusherLossless` — a [`ReformatTransform`] that runs
//! SmartCrusher in lossless-only mode.
//!
//! SmartCrusher's `crush()` tries a lossless-first rendering (compact
//! re-serialization plus, on large dict-arrays, a columnar
//! `lossless:table` form) before ever falling to the lossy
//! row-dropping path. Setting `lossless_min_savings_ratio = 0.0` makes
//! the lossless branch *always* win, so no rows are ever dropped and no
//! CCR marker is minted. The result is strictly denser-but-equivalent
//! bytes — exactly the reformat contract — and on large structured
//! arrays it beats plain whitespace minification.
//!
//! Belt-and-suspenders: if a CCR marker ever appears in the output (the
//! lossy path somehow fired), we refuse and hand back the original. A
//! reformat must never drop data without a retrieval path.
//!
//! [`ReformatTransform`]: crate::transforms::pipeline::traits::ReformatTransform

use std::sync::OnceLock;

use crate::transforms::pipeline::traits::{ReformatOutput, ReformatTransform, TransformError};
use crate::transforms::smart_crusher::{SmartCrusher, SmartCrusherConfig};
use crate::transforms::ContentType;

const NAME: &str = "smart_crusher_lossless";

#[derive(Debug, Default, Clone, Copy)]
pub struct SmartCrusherLossless;

fn crusher() -> &'static SmartCrusher {
    static C: OnceLock<SmartCrusher> = OnceLock::new();
    C.get_or_init(|| {
        SmartCrusher::new(SmartCrusherConfig {
            // 0.0 → any lossless savings is accepted, so the
            // lossless-first branch always wins and the lossy
            // row-dropping path never runs.
            lossless_min_savings_ratio: 0.0,
            ..SmartCrusherConfig::default()
        })
    })
}

impl ReformatTransform for SmartCrusherLossless {
    fn name(&self) -> &'static str {
        NAME
    }

    fn applies_to(&self) -> &[ContentType] {
        &[ContentType::JsonArray]
    }

    fn apply(&self, content: &str) -> Result<ReformatOutput, TransformError> {
        let trimmed = content.trim();
        if trimmed.is_empty() {
            return Err(TransformError::skipped(NAME, "empty input"));
        }
        // Cheap reject for non-JSON before invoking the crusher.
        if !(trimmed.starts_with('[') || trimmed.starts_with('{')) {
            return Err(TransformError::skipped(NAME, "not json"));
        }

        let r = crusher().crush(trimmed, "", 0.0);

        // Lossless invariant: never emit dropped content. If a CCR
        // marker slipped in, or nothing shrank, hand back the original.
        if r.compressed.contains("<<ccr:") || r.compressed.len() >= content.len() {
            return Ok(ReformatOutput::from_lengths(
                content.len(),
                content.to_string(),
            ));
        }
        Ok(ReformatOutput::from_lengths(content.len(), r.compressed))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::Value;

    #[test]
    fn name_and_applies_to() {
        assert_eq!(SmartCrusherLossless.name(), "smart_crusher_lossless");
        assert_eq!(SmartCrusherLossless.applies_to(), &[ContentType::JsonArray]);
    }

    #[test]
    fn pretty_array_shrinks_losslessly() {
        let pretty = "[\n  {\n    \"a\": 1\n  },\n  {\n    \"a\": 2\n  }\n]";
        let r = SmartCrusherLossless.apply(pretty).expect("applies");
        assert!(r.bytes_saved > 0);
        assert!(!r.output.contains("<<ccr:"), "must not emit CCR marker");
    }

    #[test]
    fn large_redundant_array_stays_lossless_no_drop() {
        // The case that would trigger lossy smart_sample under a higher
        // savings threshold. Here it must stay lossless: no CCR marker,
        // and the original is recoverable. We assert no marker — the
        // strongest lossless signal the reformat exposes.
        let items: Vec<Value> = (0..2000)
            .map(|i| serde_json::json!({"name": format!("svc-{i}"), "host": "shared.svc", "tls": "ISTIO_MUTUAL"}))
            .collect();
        let content = serde_json::to_string(&Value::Array(items)).unwrap();
        let r = SmartCrusherLossless.apply(&content).expect("applies");
        assert!(!r.output.contains("<<ccr:"), "lossy path must not fire");
    }

    #[test]
    fn non_json_skipped() {
        let err = SmartCrusherLossless.apply("not json at all").expect_err("skip");
        matches!(err, TransformError::Skipped { .. });
    }
}
