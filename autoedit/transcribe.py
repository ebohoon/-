"""[2] Faster Whisper 한국어 음성 인식 + 단어 단위 타임스탬프."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from . import ffmpeg as ff
from .project import Project


def extract_audio(proj: Project) -> Path:
    out = proj.p("audio.wav")
    ff.ffmpeg(["-i", str(proj.source), "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"], out)
    return out


def load_audio(path: Path) -> np.ndarray:
    """16kHz mono WAV → float32. faster-whisper 의 PyAV 디코더를 거치지 않아 버전 충돌이 없다."""
    with wave.open(str(path), "rb") as w:
        if (w.getframerate(), w.getnchannels(), w.getsampwidth()) != (16000, 1, 2):
            raise ValueError(f"16kHz mono 16bit WAV 가 아닙니다: {path}")
        pcm = w.readframes(w.getnframes())
    return np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32768.0


def transcribe(proj: Project) -> dict:
    """transcript.json = {language, words:[{i,text,start,end,prob}], segments:[...]}"""
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("faster-whisper 가 필요합니다: pip install 'autoedit[asr]'") from e

    c = proj.cfg.transcribe
    audio = extract_audio(proj)
    model = WhisperModel(
        c.model,
        device=c.device,
        compute_type=c.compute_type,
        download_root=str(proj.cfg.path("models_dir")),
    )
    segments, info = model.transcribe(
        load_audio(audio),
        language=c.language,
        beam_size=c.beam_size,
        word_timestamps=True,
        vad_filter=c.vad_filter,
        initial_prompt=c.initial_prompt or None,
        # 앞 문맥에 끌려 같은 문장을 반복 생성하는 환각을 줄인다.
        condition_on_previous_text=False,
    )
    words, segs = [], []
    for seg in segments:
        seg_words = []
        for w in seg.words or []:
            text = w.word.strip()
            if not text:
                continue
            words.append(
                {
                    "i": len(words),
                    "text": text,
                    "start": round(float(w.start), 3),
                    "end": round(float(w.end), 3),
                    "prob": round(float(w.probability), 3),
                }
            )
            seg_words.append(words[-1]["i"])
        segs.append(
            {"start": round(seg.start, 3), "end": round(seg.end, 3), "text": seg.text.strip(), "words": seg_words}
        )
    result = {"language": info.language, "duration": info.duration, "words": words, "segments": segs}
    proj.write("transcript.json", result)
    proj.mark("transcribe")
    return result
