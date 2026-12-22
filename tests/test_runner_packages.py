"""Exercise the runner's package refresh without network or Docker access."""

import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "update_opencv_ffmpeg", ROOT / "docker/update_opencv_ffmpeg.py"
)
ffmpeg = importlib.util.module_from_spec(spec)
if importlib.util.find_spec("packaging") is None:
    # The stock Python CI image ships packaging inside pip. Exercise the
    # real version parser without installing anything in the offline test.
    from pip._vendor.packaging import version as packaging_version

    with patch.dict(sys.modules, {"packaging.version": packaging_version}):
        spec.loader.exec_module(ffmpeg)
else:
    spec.loader.exec_module(ffmpeg)


class RunnerPackageTests(unittest.TestCase):
    def test_system_upgrade_follows_per_build_metadata_and_preserves_nccl(self):
        dockerfile = (ROOT / "Dockerfile").read_text()
        runner = dockerfile.split("FROM ${CUDA_IMAGE} AS runner\n", 1)[1]
        refresh = runner.split("COPY build-metadata.yaml /workspace/build-metadata.yaml", 1)[1]
        upgrade = refresh.index(" -y upgrade")
        self.assertIn("APT::Update::Error-Mode=any update", refresh[:upgrade])
        self.assertIn("apt-mark hold libnccl2 libnccl-dev", refresh[:upgrade])
        self.assertIn("apt-get check", refresh[upgrade:])
        self.assertIn("rm -rf /var/lib/apt/lists/*", refresh[upgrade:])

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.libs = Path(tmp.name) / "wheel"
        self.libs.mkdir()
        self.source = Path(tmp.name) / "staged"
        self.dest = Path(tmp.name) / "installed"
        (self.source / "lib").mkdir(parents=True)
        for lib, abi in (("avcodec", 63), ("avformat", 63), ("avutil", 61),
                         ("swresample", 7), ("swscale", 10)):
            (self.libs / f"lib{lib}-abcdef01.so.{abi}.1.102").write_text("bundled")
            (self.source / "lib" / f"lib{lib}-opencv.so.{abi}").write_text("patched")

    def run_update(self, current="9.0.2"):
        with patch.object(ffmpeg, "version", return_value=ffmpeg.Version(current)):
            ffmpeg.update(self.libs, self.source, self.dest)

    def test_redirects_the_whole_ffmpeg_set_only(self):
        other = self.libs / "libavif-abcdef01.so.16.4.2"
        other.write_text("keep")
        self.run_update()
        self.assertEqual(other.read_text(), "keep")
        for path in self.libs.iterdir():
            if path != other:
                self.assertTrue(path.is_symlink())
                self.assertEqual(path.read_text(), "patched")

    def test_keeps_newer_wheel(self):
        self.run_update("9.1.1")
        self.assertFalse(self.dest.exists())
        self.assertTrue(all(p.read_text() == "bundled" for p in self.libs.iterdir()))

    def test_abi_mismatch_fails_before_changing_any_library(self):
        (self.source / "lib/libswscale-opencv.so.10").unlink()
        with self.assertRaisesRegex(RuntimeError, "libswscale"):
            self.run_update()
        self.assertFalse(self.dest.exists())
        self.assertTrue(all(p.read_text() == "bundled" for p in self.libs.iterdir()))


if __name__ == "__main__":
    unittest.main()
