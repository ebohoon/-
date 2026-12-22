"""[2] Faster Whisper 한국어 음성 인식 + 단어 단위 타임스탬프."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np

from . import detect
from . import ffmpeg as ff
from .ko import split_sentences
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


def _run(model, audio: np.ndarray, c, offset: float = 0.0, vad: bool | None = None) -> tuple[list[dict], object]:
    segments, info = model.transcribe(
        audio,
        language=c.language,
        beam_size=c.beam_size,
        word_timestamps=True,
        vad_filter=c.vad_filter if vad is None else vad,
        initial_prompt=c.initial_prompt or None,
        # 앞 문맥에 끌려 같은 문장을 반복 생성하는 환각을 줄인다.
        condition_on_previous_text=False,
    )
    words = []
    for seg in segments:
        for w in seg.words or []:
            text = w.word.strip()
            if text:
                words.append(
                    {
                        "text": text,
                        "start": round(float(w.start) + offset, 3),
                        "end": round(float(w.end) + offset, 3),
                        "prob": round(float(w.probability), 3),
                    }
                )
    return words, info


def repair(proj: Project, model, audio: np.ndarray, words: list[dict]) -> tuple[list[dict], list[dict]]:
    """의심스러운 말소리 덩어리를 하나씩 따로 다시 인식해 원래 결과를 교체한다.

    Whisper 는 말하다 멈춘 문장을 뒤 문장과 합쳐 '깔끔하게' 받아쓰곤 한다. 덩어리를
    잘라서 들려주면 실제로 한 말이 그대로 나오고, 이후 문장 재시작 탐지가 이를 잡는다.
    """
    c = proj.cfg.transcribe
    duration = len(audio) / 16000
    isl = detect.islands(detect.raw_silences(proj), duration)
    report, accepted = [], []
    for n in detect.suspicious_islands(words, isl, c.repair_min_rate, c.repair_max_island):
        a, b = isl[n]
        pad = 0.15
        lo, hi = max(0.0, a - pad), min(duration, b + pad)
        new, _ = _run(model, audio[int(lo * 16000) : int(hi * 16000)], c, offset=lo, vad=False)
        before = " ".join(w["text"] for w in words if a <= (w["start"] + w["end"]) / 2 < b)
        # 짧은 소음 조각에서는 환각이 나오기 쉽다. 확신이 낮으면 원래 결과를 유지한다.
        if not new or sum(w["prob"] for w in new) / len(new) < 0.5:
            continue
        for w in new:
            start = max(w["start"], a)
            w["start"], w["end"] = round(start, 3), round(min(max(w["end"], start + 0.05), b), 3)
        new[-1]["eos"] = True  # 덩어리 끝은 문장 경계로 취급한다
        accepted.append((n, new))
        report.append({"start": round(a, 2), "end": round(b, 2), "before": before, "after": " ".join(w["text"] for w in new)})
    if not accepted:
        return words, report
    done = {n for n, _ in accepted}

    def replaced(w: dict) -> bool:
        m = (w["start"] + w["end"]) / 2
        for n, (a, b) in enumerate(isl):
            if a <= m < b:
                return n in done
        # 무음에 놓인 단어는 앞뒤 덩어리 중 하나라도 다시 인식했다면 그 결과에 포함돼 있다
        prev = max((n for n, (_, b) in enumerate(isl) if b <= m), default=None)
        nxt = min((n for n, (a, _) in enumerate(isl) if a > m), default=None)
        return prev in done or nxt in done

    merged = [w for w in words if not replaced(w)] + [w for _, new in accepted for w in new]
    merged.sort(key=lambda w: w["start"])
    return merged, report


def transcribe(proj: Project) -> dict:
    """transcript.json = {language, words:[{i,text,start,end,prob}], segments:[문장], repaired:[...]}"""
    try:
        from faster_whisper import WhisperModel
    except ImportError as e:  # pragma: no cover
        raise RuntimeError("faster-whisper 가 필요합니다: pip install 'autoedit[asr]'") from e

    c = proj.cfg.transcribe
    audio = load_audio(extract_audio(proj))
    model = WhisperModel(
        c.model,
        device=c.device,
        compute_type=c.compute_type,
        download_root=str(proj.cfg.path("models_dir")),
    )
    words, info = _run(model, audio, c)
    report: list[dict] = []
    if c.repair and words:
        words, report = repair(proj, model, audio, words)
    for i, w in enumerate(words):
        w["i"] = i
    result = {
        "language": info.language,
        "duration": info.duration,
        "words": words,
        "segments": split_sentences(words),
        "repaired": report,
    }
    proj.write("transcript.json", result)
    proj.mark("transcribe")
    return result
