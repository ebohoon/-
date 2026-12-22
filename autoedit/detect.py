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


def speech_level(path: str) -> float | None:
    """말소리 구간의 평균 음량(LUFS). 게이팅이 들어가 무음 길이에 영향받지 않는다."""
    proc = ff.ffmpeg(["-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"])
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", proc.stderr)
    return float(m[-1]) if m else None


def raw_silences(proj: Project) -> list[tuple[float, float]]:
    """오디오 실측 무음 구간(단어 보호 적용 전)."""
    cfg = proj.cfg.detect.silence
    noise_db = cfg.noise_db
    if cfg.adaptive:
        level = speech_level(proj.p("audio.wav"))
        if level is not None:
            # 기준 음량(-23 LUFS)보다 작게 녹음된 만큼만 임계값을 내린다.
            noise_db += min(0.0, level + 23.0)
    return measure_silences(proj.p("audio.wav"), noise_db, cfg.min_silence)


def islands(silences: list[tuple[float, float]], duration: float, min_len: float = 0.3) -> list[tuple[float, float]]:
    """무음 사이의 말소리 덩어리."""
    out, pos = [], 0.0
    for s, e in silences:
        if s - pos >= min_len:
            out.append((pos, s))
        pos = max(pos, e)
    if duration - pos >= min_len:
        out.append((pos, duration))
    return out


def suspicious_islands(words: list[dict], isl: list[tuple[float, float]], min_rate: float, max_len: float) -> list[int]:
    """인식 결과를 믿기 어려운 덩어리의 번호.

    (a) 말소리 길이에 비해 단어가 너무 적다 → 말이 누락됐다
    (b) 단어가 무음 한가운데 놓였다 → 시각이 밀렸다. 양옆 덩어리가 모두 의심 대상
    """
    mids = [(w["start"] + w["end"]) / 2 for w in words]
    flagged: set[int] = set()
    for n, (a, b) in enumerate(isl):
        if b - a < 0.8 or b - a > max_len:
            continue
        count = sum(1 for m in mids if a <= m < b)
        if count / (b - a) < min_rate:
            flagged.add(n)
    for m in mids:
        if any(a <= m < b for a, b in isl):
            continue
        # 무음에 놓인 단어: 가장 가까운 앞뒤 덩어리를 의심한다
        before = [n for n, (a, b) in enumerate(isl) if b <= m]
        after = [n for n, (a, b) in enumerate(isl) if a > m]
        for n in before[-1:] + after[:1]:
            if isl[n][1] - isl[n][0] <= max_len:
                flagged.add(n)
    return sorted(flagged)


def protect_words(silences: list[tuple[float, float]], words: list[dict], min_silence: float) -> list[tuple[float, float]]:
    """무음 구간에서 인식된 단어가 있는 부분을 뺀다.

    작게 말한 구간이 음량 기준으로는 무음으로 잡힐 수 있다. 말이 인식됐다면 무음이 아니다.
    Whisper 가 단어 끝을 쉼까지 늘려 잡는 경우가 있어 단어당 보호 길이는 1초로 제한한다.
    """
    spans = [(w["start"], min(w["end"], w["start"] + 1.0)) for w in words if w.get("prob", 1.0) >= 0.3]
    out = []
    for s, e in silences:
        pos = s
        for ws, we in spans:
            if we <= pos or ws >= e:
                continue
            if ws - pos >= min_silence:
                out.append((pos, ws))
            pos = max(pos, we)
        if e - pos >= min_silence:
            out.append((pos, e))
    return out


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


def detect_unclear(words: list[dict], max_sec_per_char: float = 1.0) -> list[dict]:
    """한 글자에 1초 넘게 걸린 '단어'. 실제 말이 아니라 숨소리·소음을 받아쓴 경우가 대부분이다."""
    out = []
    for i, w in enumerate(words):
        t = norm(w["text"])
        if not t or re.search(r"[0-9a-z]", t):  # 숫자·약어는 표기보다 길게 읽힌다
            continue
        if (w["end"] - w["start"]) / len(t) > max_sec_per_char:
            s, e = _word_span(words, i, i)
            out.append(_cand("unclear", s, e, "불명확한 소리 (숨소리·소음 가능)", w["text"], "cut", 0.6))
    return out


# ---------------------------------------------------------------- 반복 발화
def detect_repeats(words: list[dict], cfg) -> list[dict]:
    """'그래서 그래서', '우리가 이걸 우리가 이걸' 처럼 바로 이어지는 반복. 앞쪽을 지운다."""
    toks = [norm(w["text"]) for w in words]
    emphasis = {norm(x) for x in cfg.emphasis}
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
                # '정말 정말', 'very, very' 같은 강조 반복은 말실수가 아니므로 기본 유지로 둔다.
                emphatic = all(t in emphasis for t in a)
                out.append(
                    _cand("repeat", s, e, f"강조 반복 ×{reps + 1} (문맥 확인)" if emphatic else f"반복 발화 ×{reps + 1}",
                          text, "keep" if emphatic else "cut", 0.5 if emphatic else 0.9)
                )
                i = last + 1 + size  # 남기는 마지막 발화는 다시 검사하지 않는다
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
        fillers = detect_fillers(words, cfg.filler)
        cands += fillers
        # 길게 끈 추임새는 이미 추임새 후보다. 중복으로 올리지 않는다.
        cands += [u for u in detect_unclear(words) if not any(f["start"] == u["start"] for f in fillers)]
    if cfg.repeat.enabled:
        found = detect_restarts(words, cfg.repeat) + detect_repeats(words, cfg.repeat)
        # 같은 구간을 두 탐지기가 함께 잡으면 더 넓은 쪽 하나만 남긴다.
        found.sort(key=lambda c: (c["start"], -(c["end"] - c["start"])))
        kept: list[dict] = []
        for c in found:
            if not any(k["start"] <= c["start"] + 0.05 and c["end"] <= k["end"] + 0.05 for k in kept):
                kept.append(c)
        cands += kept
    cands.sort(key=lambda c: (c["start"], c["end"]))
    for n, c in enumerate(cands):
        c["id"] = f"c{n:04d}"
    return cands


def detect(proj: Project) -> list[dict]:
    cfg = proj.cfg.detect
    transcript = proj.read("transcript.json")
    silences: list[tuple[float, float]] = []
    if cfg.silence.enabled:
        silences = raw_silences(proj)
        if cfg.silence.protect_words:
            silences = protect_words(silences, transcript["words"], cfg.silence.min_silence)
    cands = build_candidates(transcript["words"], silences, proj.info["duration"], cfg)
    proj.write("candidates.json", cands)
    proj.mark("detect")
    return cands
