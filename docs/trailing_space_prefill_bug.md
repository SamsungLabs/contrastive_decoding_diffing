# Trailing Space Prefill Bug

Prefills `"The "`, `"In "`, etc. tokenize as `["The", " "]`. After the bare space token, only non-space-prefixed tokens are valid continuations — which are mostly digits. This forces numeric generation and kills diversity.

**Fix:** drop trailing spaces → `"The"`, `"In"`, `"A"`, `"It"`. The model then emits `" The"` as a single token and continues naturally.

Applied in `resources/prefill_candidates_contrastive.json` and paper.
