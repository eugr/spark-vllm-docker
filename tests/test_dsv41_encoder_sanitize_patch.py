"""Tests for the DeepSeek-V4.1 1214 encoder image-placeholder sanitize patch.

Covers the jundot/omlx#3591 / #4010 / PR #4011 failure mode where literal
image-placeholder strings in textual message fields raise ValueError instead of
being sanitized to ``[image]``.
"""

import copy
import hashlib
import importlib.util
import os
import pathlib
import py_compile
import shutil
import stat
import subprocess
import tempfile
import unittest

PROJECT = pathlib.Path(__file__).resolve().parent.parent
MOD_DIR = PROJECT / "mods/deepseek-v4.1-flash-1214-spark"
ENCODER_DIR = MOD_DIR / "encoder"
ENCODER_PATH = ENCODER_DIR / "encoding.py"
SHA256_PATH = ENCODER_DIR / "encoder.sha256"
PATCH_PATH = ENCODER_DIR / "sanitize-image-placeholder.patch"
STANDALONE_MOD_DIR = PROJECT / "mods/fix-dsv41-image-placeholder"
STANDALONE_RUN_SH = STANDALONE_MOD_DIR / "run.sh"
STANDALONE_PATCH_PATH = STANDALONE_MOD_DIR / "sanitize-image-placeholder.patch"
RECIPE_PATH = PROJECT / "recipes/deepseek-v4.1-flash-1214.yaml"


def _load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _image_token_spans(prompt, token: str):
    return [
        (start, end)
        for start, end in prompt.special_spans
        if prompt[start:end] == token
    ]


class TestDsv41EncoderSanitizePatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.site = pathlib.Path(cls._tmpdir.name)
        cls.target = cls.site / "vllm/tokenizers/deepseek_v41_encoding.py"
        cls.target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ENCODER_PATH, cls.target)

        result = subprocess.run(
            [
                "patch",
                "--quiet",
                "--batch",
                "--forward",
                "--fuzz=0",
                "-p1",
                "-d",
                str(cls.site),
            ],
            input=PATCH_PATH.read_bytes(),
            capture_output=True,
        )
        if result.returncode != 0:
            raise AssertionError(
                f"patch failed (rc={result.returncode}): "
                f"{result.stdout.decode(errors='replace')}"
                f"{result.stderr.decode(errors='replace')}"
            )

        py_compile.compile(str(cls.target), doraise=True)
        cls.orig = _load_module("dsv41_enc_orig", ENCODER_PATH)
        cls.patched = _load_module("dsv41_enc_patched", cls.target)

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_vendored_encoder_and_sha256_remain_verbatim(self):
        expected_hash, filename = SHA256_PATH.read_text().strip().split()
        self.assertEqual(filename, "encoding.py")
        actual_hash = hashlib.sha256(ENCODER_PATH.read_bytes()).hexdigest()
        self.assertEqual(actual_hash, expected_hash)

    def test_dockerfile_and_run_sh_apply_patch_after_install(self):
        dockerfile = (PROJECT / "Dockerfile").read_text()
        self.assertIn(
            'cp /opt/dsv41-1214/encoder/encoding.py "$SITE/vllm/tokenizers/deepseek_v41_encoding.py"; \\\n'
            '    patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE" < /opt/dsv41-1214/encoder/sanitize-image-placeholder.patch;',
            dockerfile,
        )
        run_sh = (MOD_DIR / "run.sh").read_text()
        self.assertIn(
            'cp /model/encoding/encoding.py "$SITE_PACKAGES/vllm/tokenizers/deepseek_v41_encoding.py"\n'
            'patch --quiet --batch --forward --fuzz=0 -p1 -d "$SITE_PACKAGES" < "$MOD_DIR/encoder/sanitize-image-placeholder.patch"',
            run_sh,
        )
        recipe = RECIPE_PATH.read_text()
        self.assertIn("mods:\n  - mods/fix-dsv41-image-placeholder\n", recipe)

    def test_standalone_mod_patch_matches_encoder_patch(self):
        self.assertEqual(
            STANDALONE_PATCH_PATH.read_bytes(),
            PATCH_PATH.read_bytes(),
        )
        mode = STANDALONE_RUN_SH.stat().st_mode
        self.assertTrue(mode & stat.S_IXUSR, "run.sh must be executable")

    def test_standalone_mod_applies_skips_and_fails_loudly(self):
        with tempfile.TemporaryDirectory() as td:
            site = pathlib.Path(td)
            env = {**os.environ, "VLLM_SITE_PACKAGES": str(site)}

            # Missing target file fails loudly.
            missing = subprocess.run(
                [str(STANDALONE_RUN_SH)], env=env, capture_output=True, text=True
            )
            self.assertNotEqual(missing.returncode, 0)
            self.assertIn("not found", missing.stderr)

            target = site / "vllm/tokenizers/deepseek_v41_encoding.py"
            target.parent.mkdir(parents=True)
            shutil.copyfile(ENCODER_PATH, target)

            # First run applies cleanly.
            first = subprocess.run(
                [str(STANDALONE_RUN_SH)], env=env, capture_output=True, text=True
            )
            self.assertEqual(first.returncode, 0, first.stdout + first.stderr)
            self.assertIn("Applied", first.stdout)
            self.assertEqual(target.read_bytes(), self.target.read_bytes())

            # Second run detects already-applied and skips cleanly.
            second = subprocess.run(
                [str(STANDALONE_RUN_SH)], env=env, capture_output=True, text=True
            )
            self.assertEqual(second.returncode, 0, second.stdout + second.stderr)
            self.assertIn("already applied", second.stdout)

            # Incompatible file fails loudly.
            target.write_text("# incompatible encoder\n")
            bad = subprocess.run(
                [str(STANDALONE_RUN_SH)], env=env, capture_output=True, text=True
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("could not be applied", bad.stderr)

    def test_reinstall_and_patch_is_repeatable(self):
        with tempfile.TemporaryDirectory() as td:
            site = pathlib.Path(td)
            target = site / "vllm/tokenizers/deepseek_v41_encoding.py"
            target.parent.mkdir(parents=True, exist_ok=True)
            for _ in range(2):
                shutil.copyfile(ENCODER_PATH, target)
                res = subprocess.run(
                    [
                        "patch",
                        "--quiet",
                        "--batch",
                        "--forward",
                        "--fuzz=0",
                        "-p1",
                        "-d",
                        str(site),
                    ],
                    input=PATCH_PATH.read_bytes(),
                    capture_output=True,
                )
                self.assertEqual(res.returncode, 0, res.stderr.decode(errors="replace"))

    def test_unpatched_reproduces_omlx_3591(self):
        tok = self.orig.IMAGE_PLACEHOLDER
        with self.assertRaises(ValueError):
            self.orig.process_image_messages(
                [{"role": "tool", "content": f"log line with {tok} inside"}]
            )
        with self.assertRaises(ValueError):
            self.orig.process_image_messages(
                [{"role": "user", "content": [{"type": "text", "text": tok}]}]
            )
        with self.assertRaises(ValueError):
            self.orig.process_image_messages(
                [{"role": "assistant", "reasoning_content": tok}]
            )

    def test_process_image_messages_sanitizes_all_textual_fields(self):
        tok = self.patched.IMAGE_PLACEHOLDER
        messages = [
            {"role": "tool", "content": f"log line with {tok} and {tok} inside"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": f"prefix {tok} suffix"},
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "content": [{"type": "text", "text": f"nested {tok}"}],
                    },
                ],
            },
            {"role": "assistant", "reasoning_content": f"quoted {tok}"},
        ]
        snapshot = copy.deepcopy(messages)

        processed, images = self.patched.process_image_messages(messages)

        self.assertEqual(messages, snapshot)
        self.assertEqual(images, [])
        self.assertEqual(processed[0]["content"], "log line with [image] and [image] inside")
        self.assertEqual(processed[1]["content_blocks"][0]["text"], "prefix [image] suffix")
        self.assertEqual(
            processed[1]["content_blocks"][1]["content"][0]["text"],
            "nested [image]",
        )
        self.assertEqual(processed[2]["reasoning_content"], "quoted [image]")

    def test_validate_no_image_sp_tokens_sanitizes_in_place(self):
        tok = self.patched.IMAGE_PLACEHOLDER
        msg = {
            "role": "assistant",
            "content": f"err: {tok}",
            "reasoning_content": f"saw: {tok}",
        }
        self.patched._validate_no_image_sp_tokens(msg)
        self.assertEqual(msg["content"], "err: [image]")
        self.assertEqual(msg["reasoning_content"], "saw: [image]")

    def test_encode_messages_sanitizes_without_mutating_inputs(self):
        tok = self.patched.IMAGE_PLACEHOLDER
        context = [{"role": "system", "content": f"never emit {tok}"}]
        messages = [
            {"role": "user", "content": f"check {tok}"},
            {
                "role": "assistant",
                "content": "calling tool",
                "reasoning_content": f"thought about {tok}",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "read_log", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": f"400: {tok}"},
            {
                "role": "user",
                "content": [{"type": "text", "text": f"list block {tok}"}],
            },
        ]
        ctx_snapshot = copy.deepcopy(context)
        msg_snapshot = copy.deepcopy(messages)

        prompt, media = self.patched.encode_messages(
            messages,
            thinking_mode="thinking",
            context=context,
            drop_thinking=False,
            return_multi_modal_data=True,
        )

        self.assertEqual(context, ctx_snapshot)
        self.assertEqual(messages, msg_snapshot)
        self.assertEqual(media["images"], [])
        self.assertNotIn(tok, str(prompt))
        self.assertEqual(_image_token_spans(prompt, tok), [])
        # context is prefix-excluded from the rendered prompt, so only the 4
        # occurrences inside messages appear in the output.
        for expected in (
            "check [image]",
            "thought about [image]",
            "<tool_result>400: [image]</tool_result>",
            "list block [image]",
        ):
            self.assertIn(expected, str(prompt))
        self.assertEqual(str(prompt).count("[image]"), 4)

    def test_real_image_block_preserved_alongside_literal_placeholder(self):
        tok = self.patched.IMAGE_PLACEHOLDER
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "text", "text": f"literal token: {tok}"},
                ],
            }
        ]
        snapshot = copy.deepcopy(messages)

        prompt, media = self.patched.encode_messages(
            messages,
            thinking_mode="chat",
            return_multi_modal_data=True,
        )

        self.assertEqual(messages, snapshot)
        self.assertEqual(len(media["images"]), 1)
        self.assertEqual(str(prompt).count(tok), 1)
        self.assertEqual(len(_image_token_spans(prompt, tok)), 1)
        self.assertIn("literal token: [image]", str(prompt))

    def test_clean_messages_render_identically(self):
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {
                "role": "assistant",
                "content": "Hi there!",
                "reasoning_content": "Greet the user.",
            },
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA=="}},
                    {"type": "text", "text": "What is this?"},
                ],
            },
        ]
        orig_prompt, orig_media = self.orig.encode_messages(
            messages,
            thinking_mode="thinking",
            drop_thinking=False,
            return_multi_modal_data=True,
        )
        new_prompt, new_media = self.patched.encode_messages(
            messages,
            thinking_mode="thinking",
            drop_thinking=False,
            return_multi_modal_data=True,
        )
        self.assertEqual(str(new_prompt), str(orig_prompt))
        self.assertEqual(new_prompt.special_spans, orig_prompt.special_spans)
        self.assertEqual(new_media, orig_media)


if __name__ == "__main__":
    unittest.main()
