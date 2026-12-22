"""[6] 자막 생성: 단어 → 큐(1~2줄) → SRT / ASS / Remotion props. 키워드 강조 포함."""

from __future__ import annotations

import functools
import math
import os
import subprocess

from .config import CaptionStyle, KeywordStyle, StyleCfg
from .ko import has_number, is_sentence_end
from .keywords import extract_keywords, match_keyword
from .project import Project


# ---------------------------------------------------------------- 큐 만들기
def _wrap(tokens: list[dict], max_chars: int, max_lines: int) -> list[list[dict]]:
    """어절 단위 줄바꿈. 2줄이면 길이가 비슷하게 나뉘는 지점을 고른다."""
    total = sum(len(t["text"]) for t in tokens) + len(tokens) - 1
    if total <= max_chars or len(tokens) == 1 or max_lines == 1:
        return [tokens]
    best, best_diff = None, None
    for k in range(1, len(tokens)):
        a = sum(len(t["text"]) for t in tokens[:k]) + k - 1
        b = total - a - 1
        if a <= max_chars and b <= max_chars:
            # 아래 줄이 살짝 긴 쪽이 시각적으로 안정적이다.
            diff = abs(a - b) + (0.5 if a > b else 0)
            if best_diff is None or diff < best_diff:
                best, best_diff = k, diff
    if best is None:
        best = len(tokens) // 2
    return [tokens[:best], tokens[best:]]


def _split_even(sent: list[dict], k: int, budget: int) -> list[list[dict]]:
    if k <= 1:
        return [sent]
    total = sum(len(w["text"]) for w in sent)
    out, cur, acc, done = [], [], 0, 0
    for n, w in enumerate(sent):
        cur.append(w)
        acc += len(w["text"])
        left_words, left_parts = len(sent) - n - 1, k - len(out) - 1
        target = total * (len(out) + 1) / k
        fits_next = sum(len(x["text"]) for x in cur) + len(cur) + (len(sent[n + 1]["text"]) if left_words else 0) <= budget
        if left_parts and left_words >= left_parts and (acc >= target - 1 or not fits_next or left_words == left_parts):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out


def build_cues(words: list[dict], style: CaptionStyle, offset: float = 0.0) -> list[dict]:
    """words(편집본 기준) → 자막 큐. offset 은 숏폼처럼 구간을 잘라 쓸 때의 시작 시각."""
    budget = style.max_chars * style.max_lines
    # 1) 문장·쉼 단위로 먼저 묶는다.
    sentences: list[list[dict]] = []
    cur: list[dict] = []
    for idx, w in enumerate(words):
        cur.append(w)
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        if nxt is None or is_sentence_end(w["text"]) or nxt["start"] - w["end"] > 0.6:
            sentences.append(cur)
            cur = []
    # 2) 한 화면에 안 들어가는 문장은 길이가 비슷한 조각으로 나눈다(한 단어만 남는 자막 방지).
    groups: list[list[dict]] = []
    for sent in sentences:
        chars = sum(len(w["text"]) for w in sent) + len(sent) - 1
        dur = sent[-1]["end"] - sent[0]["start"]
        k = min(len(sent), max(math.ceil(chars / budget), math.ceil(dur / style.max_duration)))
        groups.extend(_split_even(sent, k, budget))

    cues = []
    for gi, g in enumerate(groups):
        start = g[0]["start"] - offset
        end = g[-1]["end"] - offset + style.linger
        nxt_start = groups[gi + 1][0]["start"] - offset if gi + 1 < len(groups) else None
        end = max(end, start + style.min_duration)
        if nxt_start is not None:
            end = min(end, nxt_start)
        tokens = [{"text": w["text"], "hl": False, "t": round(w["start"] - offset, 3), "src": w.get("src_i", w.get("i"))} for w in g]
        cues.append(
            {
                "start": round(max(0.0, start), 3),
                "end": round(end, 3),
                "lines": _wrap(tokens, style.max_chars, style.max_lines),
            }
        )
    return cues


def mark_keywords(cues: list[dict], keywords: list[str], ks: KeywordStyle) -> list[dict]:
    """키워드·숫자 강조. 줄당 개수와 재등장 간격을 제한해 화면이 차분하게 유지되도록 한다."""
    if not ks.enabled:
        return cues
    last_hl: dict[str, float] = {}
    for cue in cues:
        for line in cue["lines"]:
            picked = 0
            for tok in line:
                if picked >= ks.max_per_line:
                    break
                key = match_keyword(tok["text"], keywords)
                if key is None and ks.highlight_numbers and has_number(tok["text"]):
                    key = "#num"
                if key is None:
                    continue
                if key != "#num" and tok["t"] - last_hl.get(key, -1e9) < ks.repeat_gap:
                    continue
                tok["hl"] = True
                last_hl[key] = tok["t"]
                picked += 1
    return cues


def cues_for(words: list[dict], keywords: list[str], style: StyleCfg, kind: str, start: float = 0.0, end: float | None = None) -> list[dict]:
    cs = style.caption_short if kind == "short" else style.caption
    sel = [w for w in words if w["start"] >= start - 0.05 and (end is None or w["end"] <= end + 0.05)]
    cues = build_cues(sel, cs, offset=start)
    if end is not None and cues:
        cues[-1]["end"] = min(cues[-1]["end"], round(end - start, 3))
    return mark_keywords(cues, keywords, style.keywords)


# ---------------------------------------------------------------- SRT
def _ts(t: float, sep: str = ",") -> str:
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def to_srt(cues: list[dict]) -> str:
    out = []
    for n, c in enumerate(cues, 1):
        text = "\n".join(" ".join(t["text"] for t in line) for line in c["lines"])
        out.append(f"{n}\n{_ts(c['start'])} --> {_ts(c['end'])}\n{text}\n")
    return "\n".join(out)


# ---------------------------------------------------------------- ASS (FFmpeg 렌더러용)
@functools.lru_cache(maxsize=None)
def _installed_fonts() -> frozenset[str]:
    try:
        out = subprocess.run(["fc-list", ":", "family"], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return frozenset()
    return frozenset(name.strip().lower() for line in out.splitlines() for name in line.split(","))


def resolve_font(style: StyleCfg) -> str:
    """설치된 폰트 중 첫 번째. 확인할 수 없으면 설정값 그대로."""
    fonts = _installed_fonts()
    for name in [style.font_family, *style.font_fallbacks]:
        if name.lower() in fonts:
            return name
    if not fonts and os.name == "nt":
        return "Malgun Gothic"  # fontconfig 가 없는 Windows: 항상 있는 한글 폰트
    return style.font_family


def _ass_color(hex_color: str, opacity: float = 1.0) -> str:
    h = hex_color.lstrip("#")
    r, g, b = h[0:2], h[2:4], h[4:6]
    return f"&H{int(round((1 - opacity) * 255)):02X}{b}{g}{r}".upper()


def _ass_time(t: float) -> str:
    cs = int(round(t * 100))
    h, cs = divmod(cs, 360000)
    m, cs = divmod(cs, 6000)
    s, cs = divmod(cs, 100)
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def _esc(text: str) -> str:
    return text.replace("\\", "").replace("{", "(").replace("}", ")")


def to_ass(
    cues: list[dict], style: StyleCfg, width: int, height: int, kind: str, safe_bottom: float = 0.0, title: str = "",
    boxed: list[tuple[float, float]] = (),
) -> str:
    """boxed: 자막 뒤에 상자를 깔 시간 구간(자료 영상처럼 배경이 밝거나 복잡한 장면)."""
    cs = style.caption_short if kind == "short" else style.caption
    font = resolve_font(style)
    size = round(cs.font_size * height)
    margin_v = round((cs.bottom_margin + safe_bottom) * height)
    outline = max(1.0, style.outline_width * height)
    text_c = _ass_color(style.text_color)
    hl_c = _ass_color(style.highlight_color)
    bold = -1 if style.font_weight >= 600 else 0
    back_c = _ass_color(style.outline_color)
    if style.box_opacity > 0:
        # BorderStyle 4(libass): 줄 전체 뒤에 박스 하나. 3 은 강조색이 바뀌는 지점마다
        # 박스가 따로 그려져 겹친 부분이 얼룩진다. Shadow 값이 박스 여백이 된다.
        border, pad, shadow = 4, 0, round(size * 0.22, 1)
        outline_c = _ass_color(style.box_color, style.box_opacity)
        back_c = outline_c
    else:
        border, pad, shadow = 1, round(outline, 1), 0
        outline_c = _ass_color(style.outline_color)
    spacing = round(style.letter_spacing * size, 2)
    fmt = "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
    side = round(width * 0.06)
    tb = style.title_bar
    lines = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        f"PlayResY: {height}",
        "WrapStyle: 2",
        "ScaledBorderAndShadow: yes",
        "",
        "[V4+ Styles]",
        fmt,
        f"Style: Cap,{font},{size},{text_c},{text_c},{outline_c},{back_c},{bold},0,0,0,100,100,{spacing},0,{border},{pad},{shadow},2,{side},{side},{margin_v},1",
        f"Style: CapBox,{font},{size},{text_c},{text_c},{_ass_color(style.box_color, 0.6)},{_ass_color(style.box_color, 0.6)},{bold},0,0,0,100,100,{spacing},0,4,0,{round(size * 0.22, 1)},2,{side},{side},{margin_v},1",
        f"Style: Title,{font},{round(tb.font_size * height)},{text_c},{text_c},{_ass_color(style.outline_color)},{_ass_color(style.outline_color)},-1,0,0,0,100,100,{spacing},0,1,{round(outline, 1)},0,8,{side},{side},{round(tb.top_margin * height)},1",
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    fade = f"{{\\fad({style.fade_ms},{style.fade_ms})}}" if style.fade_ms else ""
    if title and kind == "short" and tb.enabled and cues:
        lines.append(f"Dialogue: 1,{_ass_time(0)},{_ass_time(cues[-1]['end'] + 3600)},Title,,0,0,0,,{_esc(title)}")
    if cs.enabled:
        for c in cues:
            rows = []
            for line in c["lines"]:
                parts = []
                for t in line:
                    txt = _esc(t["text"])
                    parts.append(f"{{\\c{hl_c[:2] + hl_c[4:]}&}}{txt}{{\\c{text_c[:2] + text_c[4:]}&}}" if t["hl"] else txt)
                rows.append(" ".join(parts))
            mid = (c["start"] + c["end"]) / 2
            name = "CapBox" if any(a <= mid < b for a, b in boxed) else "Cap"
            lines.append(f"Dialogue: 0,{_ass_time(c['start'])},{_ass_time(c['end'])},{name},,0,0,0,,{fade}{'\\N'.join(rows)}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- 단계
def write_captions(proj: Project) -> list[dict]:
    """captions.json / .srt 를 현재 대본·키워드로 다시 쓴다(단계 상태는 건드리지 않는다)."""
    from . import ffmpeg as ff

    words = proj.read("transcript_edited.json")["words"]
    keywords = (proj.read("keywords.json") or {}).get("keywords", [])
    cues = cues_for(words, keywords, proj.cfg.style_cfg, "longform")
    proj.write("captions.json", {"cues": cues})
    ff.safe_output(proj.p("captions.srt")).write_text(to_srt(cues), encoding="utf-8")
    return cues


def captions(proj: Project) -> dict:
    style = proj.cfg.style_cfg
    words = proj.read("transcript_edited.json")["words"]
    ks = style.keywords
    existing = proj.read("keywords.json")
    # 사용자가 검수 화면에서 고친 키워드는 유지한다.
    if existing and existing.get("edited"):
        keywords = existing["keywords"]
    else:
        keywords = extract_keywords(words, ks.top_k, ks.always, ks.never)
        proj.write("keywords.json", {"keywords": keywords, "edited": False})
    cues = write_captions(proj)
    proj.mark("captions")
    return {"cues": len(cues), "keywords": keywords}
