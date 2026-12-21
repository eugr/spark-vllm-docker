"""Use the patched FFmpeg libraries for OpenCV until its wheel catches up."""

import ctypes
from importlib.metadata import distribution
from pathlib import Path
import shutil

from packaging.version import Version


def version(library: Path) -> Version:
    get_version = ctypes.CDLL(str(library)).av_version_info
    get_version.restype = ctypes.c_char_p
    return Version(get_version().decode())


def update(libs: Path, source: Path, dest: Path) -> None:
    # auditwheel embeds the hashed filenames in cv2's DT_NEEDED entries.
    # Keep those names, and only redirect an ABI-compatible set as a unit.
    codec, = libs.glob("libavcodec-*.so.*")
    current = version(codec)
    if current >= Version("9.1"):
        print(f"Keeping OpenCV's FFmpeg {current}")
        return

    links = {}
    for name in ("avcodec", "avformat", "avutil", "swresample", "swscale"):
        bundled, = libs.glob(f"lib{name}-*.so.*")
        major = bundled.name.split(".so.")[1].split(".")[0]
        soname = f"lib{name}-opencv.so.{major}"
        if not (source / "lib" / soname).is_file():
            raise RuntimeError(f"No ABI-compatible replacement for {bundled.name}")
        links[bundled] = dest / "lib" / soname

    shutil.copytree(source, dest, symlinks=True)
    for bundled, replacement in links.items():
        bundled.unlink()
        bundled.symlink_to(replacement)
    print(f"Updated OpenCV's FFmpeg {current} to 9.1")


if __name__ == "__main__":
    update(
        distribution("opencv-python-headless").locate_file("opencv_python_headless.libs"),
        Path("/tmp/opencv-ffmpeg"),
        Path("/opt/opencv-ffmpeg"),
    )
