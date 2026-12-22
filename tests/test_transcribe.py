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
    cfg.transcribe.repair = False  # 재인식은 아래 별도 테스트에서 다룬다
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
    assert result["words"][1] == {"text": "여러분.", "start": 0.8, "end": 1.4, "prob": 0.877, "i": 1}
    assert result["segments"][0]["words"] == [0, 1]
    assert proj.p("audio.wav").exists() and proj.done("transcribe")


def test_repair_replaces_suspicious_island(monkeypatch, cfg):
    """말하다 만 구간을 따로 다시 인식해 원래 결과를 교체한다."""
    import numpy as np

    from autoedit import detect

    proj = Project(cfg, "p")
    monkeypatch.setattr(detect, "raw_silences", lambda p: [(0.0, 1.0), (3.2, 5.0), (9.0, 10.0)])
    audio = np.zeros(160000, dtype=np.float32)
    # 원래 결과: 앞 덩어리(1.0~3.2)에는 단어 하나뿐이고 나머지는 뒤 문장에 합쳐졌다
    main = [{"text": "환자는", "start": 1.4, "end": 1.8, "prob": 0.9}] + [
        {"text": t, "start": 5.0 + i * 0.5, "end": 5.4 + i * 0.5, "prob": 0.9} for i, t in enumerate("에볼라 감염 지역에 방문한 적이 있었다.".split())
    ]
    calls = []

    class Model:
        def transcribe(self, clip, **kw):
            calls.append((len(clip) / 16000, kw["vad_filter"]))
            word = lambda w, s, e, p=0.9: types.SimpleNamespace(word=w, start=s, end=e, probability=p)
            seg = types.SimpleNamespace(words=[word(" 그", 0.2, 0.5), word(" 환자는", 0.6, 1.1), word(" 에볼라", 1.2, 1.9)])
            return iter([seg]), types.SimpleNamespace(language="ko", duration=2.5)

    out, report = transcribe.repair(proj, Model(), audio, main)
    assert calls == [(2.5, False)]  # 의심 덩어리 하나만, VAD 없이
    assert [w["text"] for w in out[:4]] == ["그", "환자는", "에볼라", "에볼라"]
    assert out[2].get("eos") and 1.0 <= out[0]["start"] and out[2]["end"] <= 3.2
    assert report[0]["before"] == "환자는" and report[0]["after"] == "그 환자는 에볼라"

    class Hallucinating(Model):
        def transcribe(self, clip, **kw):
            seg = types.SimpleNamespace(words=[types.SimpleNamespace(word=" 감사합니다", start=0.1, end=0.9, probability=0.2)])
            return iter([seg]), None

    kept, report = transcribe.repair(proj, Hallucinating(), audio, main)
    assert kept == main and report == []  # 확신이 낮으면 원래 결과 유지
