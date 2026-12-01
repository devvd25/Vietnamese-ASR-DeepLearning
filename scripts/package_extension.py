"""Đóng gói thư mục extension/ thành bản phát hành sạch trong dist/."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTENSION_DIR = PROJECT_ROOT / "extension"
DIST_DIR = PROJECT_ROOT / "dist"

EXTENSION_FILES = (
    "audio-worklet.js",
    "content.js",
    "manifest.json",
    "offscreen.html",
    "offscreen.js",
    "popup.css",
    "popup.html",
    "popup.js",
    "README.md",
    "service-worker.js",
)


def package_extension(project_root: str | Path = PROJECT_ROOT) -> Path:
    root = Path(project_root).expanduser().resolve()
    ext_dir = root / "extension"
    manifest = json.loads((ext_dir / "manifest.json").read_text(encoding="utf-8"))
    version = str(manifest["version"])
    bundle_name = f"vietnamese-asr-live-captions-v{version}"
    dist_root = root / "dist"
    target_dir = dist_root / bundle_name
    zip_path = dist_root / f"{bundle_name}.zip"

    if dist_root.is_dir():
        shutil.rmtree(dist_root)
    target_dir.mkdir(parents=True, exist_ok=True)

    with ZipFile(zip_path, "w", compression=ZIP_DEFLATED) as archive:
        for filename in EXTENSION_FILES:
            src_file = ext_dir / filename
            if not src_file.is_file():
                raise FileNotFoundError(f"Thiếu tệp extension: {src_file}")
            dst_file = target_dir / filename
            shutil.copy2(src_file, dst_file)
            archive.write(src_file, arcname=filename)

    return zip_path


def main() -> None:
    zip_path = package_extension()
    print(f"Packaged extension -> {zip_path}")


if __name__ == "__main__":
    main()
