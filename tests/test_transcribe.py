"""음성 인식 단계: 모델 없이 검증할 수 있는 부분(호출 인자, 결과 변환)."""

import inspect
import shutil
import subprocess
import types

import pytest

from autoedit import pipeline, transcribe
from autoedit.project import Project

fw = pytest.importorskip("faster_whisper")


def test_arguments_match_installed_faster_whisper(monkeypatch, cfg):
    """transcribe() 가 넘기는 인자가 설치된 faster-whisper 에 실제로 존재하는지 확인한다."""
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg 필요")
    pipeline.setup(cfg)
    src = cfg.input_dir / "a.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=160x90:r=10:d=2",
         "-f", "lavfi", "-i", "sine=d=2", "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(src)],
        check=True,
    )
    proj = Project.create(cfg, src)
    seen = {}

    class FakeModel:
        def __init__(self, model, **kw):
            inspect.signature(fw.WhisperModel.__init__).bind(None, model, **kw)
            seen["init"] = (model, kw)

        def transcribe(self, audio, **kw):
            inspect.signature(fw.WhisperModel.transcribe).bind(None, audio, **kw)
            seen["call"] = kw
            seen["audio"] = audio
            word = lambda w, s, e: types.SimpleNamespace(word=w, start=s, end=e, probability=0.87654)
            seg = types.SimpleNamespace(start=0.0, end=1.5, text=" 안녕하세요 여러분.", words=[word(" 안녕하세요", 0.1, 0.7), word(" ", 0.7, 0.7), word(" 여러분.", 0.8, 1.4)])
            return iter([seg]), types.SimpleNamespace(language="ko", duration=2.0)

    monkeypatch.setattr(fw, "WhisperModel", FakeModel)
    result = transcribe.transcribe(proj)

    assert seen["init"][0] == "large-v3" and seen["call"]["language"] == "ko" and seen["call"]["word_timestamps"] is True
    assert seen["audio"].dtype == "float32" and 31000 < len(seen["audio"]) < 33000 and abs(seen["audio"]).max() <= 1
    assert [w["text"] for w in result["words"]] == ["안녕하세요", "여러분."]  # 빈 토큰 제거, 공백 정리
    assert result["words"][1] == {"i": 1, "text": "여러분.", "start": 0.8, "end": 1.4, "prob": 0.877}
    assert result["segments"][0]["words"] == [0, 1]
    assert proj.p("audio.wav").exists() and proj.done("transcribe")
