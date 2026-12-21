"""[3] 삭제 후보 탐지: 무음 / 추임새 / 반복 발화 / 문장 재시작(말실수).

여기서는 아무것도 자르지 않는다. candidates.json 에 '후보'만 쓰고 결정은 검수 단계에서 한다.
"""

from __future__ import annotations

import re
from difflib import SequenceMatcher

from . import ffmpeg as ff
from .ko import norm, split_sentences
from .project import Project

_SIL_START = re.compile(r"silence_start: (-?[\d.]+)")
_SIL_END = re.compile(r"silence_end: (-?[\d.]+)")


def _cand(kind: str, start: float, end: float, reason: str, text: str = "", action: str = "cut", conf: float = 1.0) -> dict:
    return {
        "type": kind,
        "start": round(max(0.0, start), 3),
        "end": round(end, 3),
        "reason": reason,
        "text": text,
        "default": action,  # cut | keep
        "confidence": round(conf, 2),
    }


# ---------------------------------------------------------------- 무음
def measure_silences(path: str, noise_db: float, min_silence: float) -> list[tuple[float, float]]:
    proc = ff.ffmpeg(
        ["-i", str(path), "-vn", "-af", f"silencedetect=noise={noise_db}dB:d={min_silence}", "-f", "null", "-"]
    )
    starts = [float(x) for x in _SIL_START.findall(proc.stderr)]
    ends = [float(x) for x in _SIL_END.findall(proc.stderr)]
    return list(zip(starts, ends))


def detect_silence(silences: list[tuple[float, float]], duration: float, cfg) -> list[dict]:
    out = []
    for s, e in silences:
        # 영상 맨 앞/뒤는 호흡을 남길 필요가 없다.
        cs = 0.0 if s <= 0.05 else s + cfg.keep_padding
        ce = duration if e >= duration - 0.05 else e - cfg.keep_padding
        if ce - cs < 0.2:
            continue
        out.append(_cand("silence", cs, ce, f"무음 {e - s:.1f}초"))
    return out


# ---------------------------------------------------------------- 추임새
def _word_span(words: list[dict], a: int, b: int) -> tuple[float, float]:
    """단어 a..b 를 잘라낼 구간. 앞뒤 단어를 침범하지 않는 선에서 약간 넓힌다."""
    start, end = words[a]["start"], words[b]["end"]
    if a > 0:
        start = max(words[a - 1]["end"], start - 0.04)
    if b + 1 < len(words):
        end = min(words[b + 1]["start"], end + 0.04)
    return start, end


def detect_fillers(words: list[dict], cfg) -> list[dict]:
    strict, soft = set(cfg.strict), set(cfg.soft)
    out = []
    for i, w in enumerate(words):
        t = norm(w["text"])
        if t not in strict and t not in soft:
            continue
        if w["end"] - w["start"] > cfg.max_duration:
            continue
        s, e = _word_span(words, i, i)
        if t in strict:
            out.append(_cand("filler", s, e, "추임새", w["text"], "cut", w.get("prob", 1.0)))
        else:
            out.append(_cand("filler", s, e, "습관어(문맥 확인)", w["text"], "keep", 0.5))
    return out


# ---------------------------------------------------------------- 반복 발화
def detect_repeats(words: list[dict], cfg) -> list[dict]:
    """'그래서 그래서', '우리가 이걸 우리가 이걸' 처럼 바로 이어지는 반복. 앞쪽을 지운다."""
    toks = [norm(w["text"]) for w in words]
    out, i, n = [], 0, len(words)
    while i < n:
        hit = False
        for size in range(min(cfg.max_ngram, (n - i) // 2), 0, -1):
            a, b = toks[i : i + size], toks[i + size : i + 2 * size]
            if a == b and all(a) and sum(len(x) for x in a) >= 2:
                # 뒤에 같은 구가 또 이어지면 마지막 것만 남긴다.
                reps = 1
                while toks[i + (reps + 1) * size : i + (reps + 2) * size] == a:
                    reps += 1
                last = i + reps * size - 1
                s, _ = _word_span(words, i, last)
                e = words[last + 1]["start"]
                text = " ".join(w["text"] for w in words[i : last + 1])
                out.append(_cand("repeat", s, e, f"반복 발화 ×{reps + 1}", text, "cut", 0.9))
                i = last + 1
                hit = True
                break
        if not hit:
            i += 1
    return out


def detect_restarts(words: list[dict], cfg) -> list[dict]:
    """말하다 멈추고 같은 문장을 다시 시작한 경우(말실수/재촬영). 앞 시도를 지운다."""
    sents = split_sentences(words)
    out = []
    for i, s in enumerate(sents):
        a = norm(s["text"])
        if len(a) < 4:
            continue
        for j in range(i + 1, min(i + 1 + cfg.lookahead, len(sents))):
            b = norm(sents[j]["text"])
            if len(b) < len(a) * 0.6:
                continue
            # 뒤 문장의 앞부분이 앞 문장과 얼마나 겹치는지 본다.
            head = b[: max(len(a), 4)]
            ratio = SequenceMatcher(None, a, head).ratio()
            if ratio >= cfg.similarity:
                start = words[s["words"][0]]["start"]
                end = words[sents[j]["words"][0]]["start"]
                if i > 0:
                    start = max(words[s["words"][0] - 1]["end"], start - 0.04)
                out.append(_cand("restart", start, end, f"문장 재시작 (유사도 {ratio:.0%})", s["text"], "cut", ratio))
                break
    return out


# ---------------------------------------------------------------- 통합
def build_candidates(words: list[dict], silences: list[tuple[float, float]], duration: float, cfg) -> list[dict]:
    cands: list[dict] = []
    if cfg.silence.enabled:
        cands += detect_silence(silences, duration, cfg.silence)
    if cfg.filler.enabled:
        cands += detect_fillers(words, cfg.filler)
    if cfg.repeat.enabled:
        restarts = detect_restarts(words, cfg.repeat)
        repeats = detect_repeats(words, cfg.repeat)
        # 문장 재시작이 이미 덮는 구간의 단어 반복은 중복이므로 뺀다.
        repeats = [r for r in repeats if not any(x["start"] <= r["start"] and r["end"] <= x["end"] for x in restarts)]
        cands += restarts + repeats
    cands.sort(key=lambda c: (c["start"], c["end"]))
    for n, c in enumerate(cands):
        c["id"] = f"c{n:04d}"
    return cands


def detect(proj: Project) -> list[dict]:
    cfg = proj.cfg.detect
    transcript = proj.read("transcript.json")
    silences = (
        measure_silences(proj.p("audio.wav"), cfg.silence.noise_db, cfg.silence.min_silence)
        if cfg.silence.enabled
        else []
    )
    cands = build_candidates(transcript["words"], silences, proj.info["duration"], cfg)
    proj.write("candidates.json", cands)
    proj.mark("detect")
    return cands
