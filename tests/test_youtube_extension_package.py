from __future__ import annotations

import json
from pathlib import Path


def test_youtube_extension_manifest_declares_realtime_capture_contract() -> None:
    root = Path(__file__).resolve().parents[1]
    extension = root / "extension"
    manifest = json.loads((extension / "manifest.json").read_text(encoding="utf-8"))

    assert manifest["manifest_version"] == 3
    assert manifest["version"] == "2.0.0"
    assert int(manifest["minimum_chrome_version"]) >= 116
    assert {"activeTab", "offscreen", "scripting", "storage", "tabCapture"}.issubset(
        manifest["permissions"]
    )
    assert "commands" in manifest
    assert "toggle-captions" in manifest["commands"]
    assert manifest["background"] == {
        "service_worker": "service-worker.js",
        "type": "module",
    }
    assert manifest["action"]["default_popup"] == "popup.html"
    assert manifest["content_scripts"][0]["matches"] == [
        "https://www.youtube.com/*",
        "https://m.youtube.com/*",
        "https://music.youtube.com/*",
    ]
    assert "ws://127.0.0.1:8765" in manifest["content_security_policy"][
        "extension_pages"
    ]
    for filename in (
        "audio-worklet.js",
        "content.js",
        "offscreen.html",
        "offscreen.js",
        "popup.css",
        "popup.html",
        "popup.js",
        "service-worker.js",
    ):
        assert (extension / filename).is_file(), filename

    popup_html = (extension / "popup.html").read_text(encoding="utf-8")
    assert "Wav2Vec2-Vietnamese" in popup_html
    assert "Whisper fine-tuned" in popup_html
    assert 'value="2"' in popup_html
    assert 'id="transcript-history"' in popup_html
    assert 'id="export-srt-button"' in popup_html
    assert 'id="copy-history-button"' in popup_html
    assert 'id="font-size"' in popup_html


def test_packaged_extension_dist_stays_in_sync_with_extension_source() -> None:
    from scripts.package_extension import EXTENSION_FILES, package_extension

    root = Path(__file__).resolve().parents[1]
    zip_path = package_extension(root)
    assert zip_path.is_file()
    bundle_dir = zip_path.with_suffix("")
    for filename in EXTENSION_FILES:
        assert (bundle_dir / filename).read_bytes() == (
            root / "extension" / filename
        ).read_bytes(), filename

