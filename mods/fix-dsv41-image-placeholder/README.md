# fix-dsv41-image-placeholder

Applies `sanitize-image-placeholder.patch` (adapted from `jundot/omlx` PR #4011
/ issue #3591) to the installed DeepSeek-V4.1-Flash-1214 prompt encoder at
`vllm/tokenizers/deepseek_v41_encoding.py`.

Literal `<｜deepseek_image｜>` text in message `content`, `reasoning_content`,
or list-content text blocks (including nested `tool_result` lists) is replaced
with `[image]` instead of raising `ValueError` (HTTP `400`). Real image content
blocks keep their special span, and `encode_messages` shallow-copies message
dicts before sanitizing so caller inputs are not mutated.

## Behavior

- Safe to keep enabled in `recipes/deepseek-v4.1-flash-1214.yaml`: skips
  cleanly via `git apply --reverse --check` when the patch is already baked
  into a rebuilt `vllm-node-dsv41-exl3` image or re-run in the same container.
- Applies at launch time on older `vllm-node-dsv41-exl3` images without
  requiring a rebuild.
- Fails loudly if `vllm/tokenizers/deepseek_v41_encoding.py` is missing or does
  not match the pinned 1214 encoder.
- `sanitize-image-placeholder.patch` is kept byte-identical to
  `mods/deepseek-v4.1-flash-1214-spark/encoder/sanitize-image-placeholder.patch`
  (checked by `tests/test_dsv41_encoder_sanitize_patch.py`).
