from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from src import preprocessing
from src.preprocessing import load_audio, normalize_transcript, preprocess_audio


def _write_pcm_wav(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    pcm = np.clip(samples * 32767, -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(sample_rate)
        handle.writeframes(pcm.tobytes())


def test_normalize_transcript_preserves_vietnamese_and_normalizes_spacing() -> None:
    decomposed = "  TO\u0302I   ye\u0302u   Tiếng   Việt!  "
    assert normalize_transcript(decomposed) == "tôi yêu tiếng việt!"


def test_normalize_transcript_rejects_empty_text() -> None:
    with pytest.raises(ValueError, match="rỗng"):
        normalize_transcript(" \n\t ")


def test_normalize_domain_codes_converts_spoken_class_code_after_context() -> None:
    text = "xin chào lớp este hai bade mình là đặng công vũ"

    normalized, replacements = preprocessing.normalize_domain_codes(
        text, ["ST23D"]
    )

    assert normalized == "xin chào lớp st23d mình là đặng công vũ"
    assert replacements == [("este hai bade", "st23d")]


def test_normalize_domain_codes_accepts_common_asr_homophones() -> None:
    text = "xin chào lớp ế tê hay ba đê"

    normalized, replacements = preprocessing.normalize_domain_codes(
        text, ["ST23D"]
    )

    assert normalized == "xin chào lớp st23d"
    assert replacements == [("ế tê hay ba đê", "st23d")]


@pytest.mark.parametrize(
    "spoken",
    ["tê hay bờ đê", "ế tê hay bơ đê"],
)
def test_normalize_domain_codes_accepts_phowhisper_class_code_variants(
    spoken: str,
) -> None:
    text = f"xin chào lớp {spoken} mình là đặng công vũ"

    normalized, replacements = preprocessing.normalize_domain_codes(text, ["ST23D"])

    assert normalized == "xin chào lớp st23d mình là đặng công vũ"
    assert replacements == [(spoken, "st23d")]


def test_normalize_domain_codes_does_not_replace_without_code_context() -> None:
    text = "tôi nghe este hai bade trong một câu khác"

    normalized, replacements = preprocessing.normalize_domain_codes(
        text, ["ST23D"]
    )

    assert normalized == text
    assert replacements == []


def test_normalize_domain_phrases_replaces_only_an_exact_token_sequence() -> None:
    normalized, replacements = preprocessing.normalize_domain_phrases(
        "xin chờ tất cả các bạn nha",
        {"xin chờ tất cả": "xin chào tất cả"},
    )

    assert normalized == "xin chào tất cả các bạn nha"
    assert replacements == [("xin chờ tất cả", "xin chào tất cả")]

    unchanged, unchanged_replacements = preprocessing.normalize_domain_phrases(
        "xin chờ đợi tất cả các bạn",
        {"xin chờ tất cả": "xin chào tất cả"},
    )
    assert unchanged == "xin chờ đợi tất cả các bạn"
    assert unchanged_replacements == []


def test_load_audio_reads_a_valid_wav(tmp_path: Path) -> None:
    path = tmp_path / "valid.wav"
    signal = np.sin(2 * np.pi * 440 * np.arange(800) / 8000).astype(np.float32)
    _write_pcm_wav(path, signal, 8000)

    audio, sample_rate = load_audio(path)

    assert sample_rate == 8000
    assert audio.ndim == 1
    assert len(audio) == 800
    assert np.isfinite(audio).all()


def test_load_audio_rejects_missing_path(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")


def test_preprocess_audio_converts_stereo_and_resamples() -> None:
    stereo = np.stack(
        [np.ones(800, dtype=np.float32), np.zeros(800, dtype=np.float32)], axis=1
    )

    processed = preprocess_audio(stereo, sample_rate=8000, target_sample_rate=16000)

    assert processed.ndim == 1
    assert len(processed) == 1600
    assert np.allclose(processed.mean(), 0.5, atol=0.02)


def test_supported_audio_extensions_include_web_and_mobile_containers() -> None:
    for ext in (".wav", ".flac", ".ogg", ".mp3", ".m4a", ".aac", ".webm", ".opus", ".mp4"):
        assert ext in preprocessing.SUPPORTED_AUDIO_EXTENSIONS


def test_load_audio_falls_back_to_ffmpeg_when_soundfile_cannot_decode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    m4a_path = tmp_path / "recording.m4a"
    m4a_path.write_bytes(b"fake-m4a-container")
    expected_pcm = np.linspace(-0.25, 0.25, 1600, dtype="<f4")

    def fail_sf_read(*_args, **_kwargs):
        raise RuntimeError("Format not recognised")

    class FakeCompletedProcess:
        returncode = 0
        stdout = expected_pcm.tobytes()
        stderr = b""

    monkeypatch.setattr(preprocessing.sf, "read", fail_sf_read)
    monkeypatch.setattr("shutil.which", lambda cmd: "ffmpeg" if cmd == "ffmpeg" else None)
    monkeypatch.setattr(
        "subprocess.run",
        lambda *args, **kwargs: FakeCompletedProcess(),
    )

    audio, sample_rate = load_audio(m4a_path)

    assert sample_rate == 16_000
    assert audio.shape == (1600,)
    assert np.allclose(audio, expected_pcm)


def test_split_audio_chunks_prefers_silent_valley_near_chunk_limit() -> None:
    sample_rate = 100
    # 35 seconds total; speech everywhere except a quiet pause at 25.0s..25.5s
    audio = np.full(35 * sample_rate, 0.25, dtype=np.float32)
    audio[2500:2550] = 0.0001

    chunks = preprocessing.split_audio_chunks(
        audio, sample_rate=sample_rate, chunk_seconds=28.0
    )

    assert len(chunks) == 2
    first_chunk = chunks[0]
    assert 2490 <= len(first_chunk) <= 2560
    assert sum(len(c) for c in chunks) == len(audio)

