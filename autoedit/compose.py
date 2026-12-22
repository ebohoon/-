"""레이아웃 합성. 배경을 지운 인물을 브랜드 배경·장표와 한 화면에 놓는다.

A  인물 중심(장표 없음)
B  인물 + 장표: 롱폼은 장표 왼쪽·인물 오른쪽, 숏폼은 장표 위·인물 아래

장면은 사용자가 쓰는 slides.md 에서 온다(영상에서 추론하지 않는다). 장표가 있는 구간이 B,
나머지가 A 다. 장표·배경은 Pillow 로 한 번만 그리고, 움직임(인물 이동·페이드)은 FFmpeg 이 맡는다.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import ffmpeg as ff
from .config import StyleCfg
from .ko import norm, split_sentences
from .project import Project

log = logging.getLogger("autoedit.compose")

TEMPLATE = """<!--
장표(레이아웃 B) 작성법 — 이 파일을 고친 뒤:  autoedit build {id} --from scenes

## 00:12 | 장표 제목            ← 편집본 기준 시각(분:초). 그때부터 장표가 나온다
## "과업 단위로" | 장표 제목     ← 또는 따옴표 안의 말이 나오는 순간부터
- 항목은 3개 이하, 한 줄은 짧게
- 숫자나 핵심 단어를 **굵게** 쓰면 강조색이 된다
> 출처: 통계청 2026            ← (선택) 하단 작은 글씨
~ 00:31                        ← (선택) 끝나는 시각. 없으면 {sec:.0f}초 또는 다음 장표 전까지

장표가 없는 구간은 인물만 나온다(레이아웃 A).

참고용 문장별 시각(편집본 기준):
{sentences}
-->
"""


# ---------------------------------------------------------------- 장면(slides.md)


def _parse_time(text: str) -> float | None:
    m = re.fullmatch(r"(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)", text.strip())
    if not m:
        return None
    return int(m.group(1) or 0) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _find_phrase(words: list[dict], phrase: str) -> float | None:
    """말한 문구가 시작되는 시각. 띄어쓰기·문장부호는 무시한다."""
    target = norm(phrase)
    if not target:
        return None
    joined, starts = "", []
    for w in words:
        t = norm(w["text"])
        starts += [w["start"]] * len(t)
        joined += t
    pos = joined.find(target)
    return starts[pos] if pos >= 0 else None


def parse_slides(text: str, words: list[dict], duration: float, default_seconds: float) -> tuple[list[dict], list[str]]:
    """slides.md → 장면 목록(편집본 시각). 해석하지 못한 줄은 경고로 돌려준다."""
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)
    slides, warnings, cur = [], [], None
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("##"):
            anchor, _, title = line.lstrip("#").strip().partition("|")
            anchor = anchor.strip()
            quoted = re.fullmatch(r"[\"“'](.+)[\"”']", anchor)
            start = _find_phrase(words, quoted.group(1)) if quoted else _parse_time(anchor)
            cur = None
            if start is None:
                warnings.append(f"시각을 찾지 못해 건너뜁니다: {line}")
                continue
            if start >= duration:
                warnings.append(f"영상 길이를 넘어 건너뜁니다: {line}")
                continue
            cur = {"layout": "B", "start": round(start, 3), "end": None, "title": title.strip(), "bullets": [], "note": ""}
            slides.append(cur)
        elif cur is None:
            continue
        elif line.startswith(("-", "*")) and not line.startswith("**"):
            cur["bullets"].append(line[1:].strip())
        elif line.startswith(">"):
            cur["note"] = line[1:].strip()
        elif line.startswith("~"):
            end = _parse_time(line[1:])
            if end is None:
                warnings.append(f"끝 시각을 읽지 못했습니다: {line}")
            else:
                cur["end"] = end
    slides.sort(key=lambda s: s["start"])
    for i, s in enumerate(slides):
        limit = slides[i + 1]["start"] if i + 1 < len(slides) else duration
        end = s["end"] if s["end"] is not None else s["start"] + default_seconds
        s["end"] = round(min(end, limit), 3)
        s["id"] = f"slide{i + 1:02d}"
    return [s for s in slides if s["end"] - s["start"] >= 1.0], warnings


def scenes(proj: Project) -> list[dict]:
    """[8b] slides.md 를 읽어 scenes.json 을 만든다. 파일이 없으면 작성 안내가 담긴 틀을 만든다."""
    if not proj.cfg.layout.enabled:
        proj.mark("scenes")
        return []
    words = proj.read("transcript_edited.json")["words"]
    duration = proj.read("edl.json")["duration"]
    path = proj.p("slides.md")
    if not path.exists():
        lines = "\n".join(f"{int(s['start'] // 60):02d}:{int(s['start'] % 60):02d}  {s['text']}" for s in split_sentences(words))
        ff.safe_output(path).write_text(TEMPLATE.format(id=proj.id, sec=proj.cfg.layout.slide_seconds, sentences=lines), encoding="utf-8")
    slides, warnings = parse_slides(path.read_text(encoding="utf-8"), words, duration, proj.cfg.layout.slide_seconds)
    for w in warnings:
        log.warning("[%s] slides.md: %s", proj.id, w)
    proj.write("scenes.json", {"slides": slides, "warnings": warnings})
    proj.mark("scenes")
    return slides


# ---------------------------------------------------------------- 그리기(Pillow)


@lru_cache(maxsize=8)
def _fc_match(family: str, bold: bool) -> tuple[str, int] | None:
    if not shutil.which("fc-match"):
        return None
    out = subprocess.run(
        ["fc-match", "-f", "%{family}|%{file}|%{index}", f"{family}:weight={'bold' if bold else 'medium'}"],
        capture_output=True, text=True,
    ).stdout
    fam, _, rest = out.partition("|")
    file, _, index = rest.rpartition("|")
    if family.lower() not in fam.lower() or not file:
        return None
    return file, int(index or 0)


def font_file(style: StyleCfg, bold: bool) -> tuple[str, int]:
    """장표에 쓸 폰트 파일. 설정값 → 설치된 font_family·fallback → Windows 기본 한글 폰트."""
    explicit = style.font_file_bold if bold and style.font_file_bold else style.font_file
    if explicit:
        return explicit, 0
    for family in [style.font_family, *style.font_fallbacks]:
        hit = _fc_match(family, bold)
        if hit:
            return hit
    win = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    local = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft/Windows/Fonts"
    names = ["Pretendard-Bold.otf", "Pretendard-Bold.ttf", "malgunbd.ttf"] if bold else ["Pretendard-Medium.otf", "Pretendard-Regular.otf", "malgun.ttf"]
    for d in (local, win):
        for n in names:
            if (d / n).exists():
                return str(d / n), 0
    raise RuntimeError("한글 폰트를 찾지 못했습니다. 스타일 파일의 font_file 에 폰트 경로를 적어 주세요.")


def _font(style: StyleCfg, size: float, bold: bool):
    from PIL import ImageFont

    file, index = font_file(style, bold)
    return ImageFont.truetype(file, max(8, round(size)), index=index)


def _rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def draw_background(style: StyleCfg, w: int, h: int, out: Path) -> Path:
    """차콜 배경. 가운데가 살짝 밝고 가장자리가 어둡다."""
    from PIL import Image

    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    d = np.sqrt(((x / w - 0.5) / 0.75) ** 2 + ((y / h - 0.45) / 0.75) ** 2).clip(0, 1)[..., None]
    img = np.array(_rgb(style.brand.background), np.float32) * (1 - d) + np.array(_rgb(style.brand.background_edge), np.float32) * d
    # 완만한 그라데이션은 압축 후 띠가 생긴다. 아주 약한 잡음으로 막는다.
    img += np.random.default_rng(7).uniform(-0.9, 0.9, (h, w, 1)).astype(np.float32)
    Image.fromarray(img.clip(0, 255).astype(np.uint8)).save(ff.safe_output(out))
    return out


def _runs(text: str) -> list[tuple[str, bool]]:
    """'**굵게**' 표시를 (글자, 강조 여부) 조각으로 나눈다."""
    return [(p, i % 2 == 1) for i, p in enumerate(text.split("**")) if p]


def _wrap(draw, text: str, font, bold_font, max_width: float) -> list[list[tuple[str, bool]]]:
    """어절 단위로 줄을 나눈다. 강조 표시는 유지한다."""
    tokens: list[tuple[str, bool]] = []
    for run, hl in _runs(text):
        tokens += [(t, hl) for t in run.split()]
    lines, cur, width = [], [], 0.0
    space = draw.textlength(" ", font=font)
    for tok, hl in tokens:
        tw = draw.textlength(tok, font=bold_font if hl else font)
        if cur and width + space + tw > max_width:
            lines.append(cur)
            cur, width = [], 0.0
        width += (space if cur else 0) + tw
        cur.append((tok, hl))
    if cur:
        lines.append(cur)
    return lines


def draw_slide(style: StyleCfg, slide: dict, w: int, h: int, kind: str, out: Path) -> Path:
    """장표 한 장(투명 배경). 상자 없이 글자와 가는 선만 쓴다."""
    from PIL import Image, ImageDraw

    L, B = style.layout, style.brand
    short = kind == "short"
    x0 = (L.short_slide_x if short else L.slide_x) * w
    y = (L.short_slide_y if short else L.slide_y) * h
    width = (L.short_slide_width if short else L.slide_width) * w
    title_px = (L.short_title_size if short else L.title_size) * h
    body_px = (L.short_body_size if short else L.body_size) * h
    note_px = (L.short_note_size if short else L.note_size) * h

    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    text, muted, accent = _rgb(B.text), _rgb(B.muted), _rgb(B.accent)

    def put(lines, font, bold, color, px, x, leading):
        nonlocal y
        space = d.textlength(" ", font=font)
        for line in lines:
            cx = x
            for tok, hl in line:
                f = bold if hl else font
                d.text((cx, y), tok, font=f, fill=accent if hl else color)
                cx += d.textlength(tok, font=f) + space
            y += px * leading

    # 가는 강조선 → 제목 → 항목 → 출처
    rule = max(2, round(h * 0.004))
    d.rectangle([x0, y, x0 + title_px * 1.1, y + rule], fill=accent)
    y += rule + title_px * 0.55
    tf = _font(style, title_px, True)
    put(_wrap(d, slide["title"], tf, tf, width), tf, tf, text, title_px, x0, 1.28)
    y += title_px * 0.5
    bf, bb = _font(style, body_px, False), _font(style, body_px, True)
    indent = body_px * 1.1
    for bullet in slide["bullets"]:
        d.rectangle([x0, y + body_px * 0.62, x0 + body_px * 0.45, y + body_px * 0.62 + max(2, rule - 1)], fill=accent)
        put(_wrap(d, bullet, bf, bb, width - indent), bf, bb, text, body_px, x0 + indent, 1.45)
        y += body_px * 0.5
    if slide.get("note"):
        y += body_px * 0.3
        nf = _font(style, note_px, False)
        put(_wrap(d, slide["note"], nf, nf, width), nf, nf, muted, note_px, x0, 1.4)
    img.save(ff.safe_output(out))
    return out


# ---------------------------------------------------------------- FFmpeg 필터


def _ramp(a: float, b: float, d: float) -> str:
    """a 에서 올라가 b 에서 내려오는 0~1 곡선(부드러운 가감속)."""
    up = f"clip((t-{a:.3f})/{d:.3f},0,1)"
    down = f"clip(({b:.3f}-t)/{d:.3f},0,1)"
    return f"(st(0,min({up},{down}))*ld(0)*(3-2*ld(0)))"


def stage(proj: Project, kind: str, w: int, h: int, fps: float, start: float, end: float, work: Path) -> tuple[list[str], str, dict]:
    """(FFmpeg 입력 인자, filter_complex, 통계). 결과 영상 라벨은 [stage]."""
    style = proj.cfg.style_cfg
    L = style.layout
    info = ff.probe(proj.p("edited.mp4"))
    person = (proj.read("matte.json", {}) or {}).get("person", {"cx": 0.5})
    slides = [s for s in (proj.read("scenes.json", {}) or {}).get("slides", []) if s["end"] > start + 0.5 and s["start"] < end - 0.5]
    dur = end - start
    d = min(L.transition, 1.0)

    # 인물 크기: 발치(프레임 아래쪽)는 화면 바닥에 붙이고 머리 꼭대기를 정해진 높이에 맞춘다.
    short = kind == "short"
    ratio = L.short_person_height if short else L.person_height
    if not ratio:
        target = L.short_person_top if short else L.person_top
        ratio = (1 - target) / max(0.2, 1 - person.get("top", 0.0))
        ratio = min(max(ratio, 0.5), 1.6 if not short else 1.0)
    ph = ff.even(h * ratio)
    pw = ff.even(ph * info["width"] / info["height"])
    xa = L.person_x * w - person["cx"] * pw if kind != "short" else 0.5 * w - person["cx"] * pw
    xb = L.person_x_slide * w - person["cx"] * pw if kind != "short" else xa
    y = h - ph

    bg = draw_background(style, w, h, work / "background.png")
    seek = ["-ss", f"{start:.3f}", "-t", f"{dur:.3f}"]
    inputs = [*seek, "-i", str(proj.p("edited.mp4")), *seek, "-i", str(proj.p("alpha.mp4")), "-loop", "1", "-framerate", f"{fps:.6f}", "-i", str(bg)]
    graph = [
        f"[0:v]fps={fps},setpts=PTS-STARTPTS,scale={pw}:{ph}:flags=lanczos,format=yuv420p[pv]",
        f"[1:v]fps={fps},setpts=PTS-STARTPTS,scale={pw}:{ph}:flags=bilinear,format=gray[pa]",
        "[pv][pa]alphamerge[person]",
        "[2:v]format=yuv420p,setsar=1[bg0]",
    ]
    last, spans = "bg0", []
    for n, s in enumerate(slides):
        a, b = max(0.0, s["start"] - start), min(dur, s["end"] - start)
        png = draw_slide(style, s, w, h, kind, work / f"{s['id']}.png")
        inputs += ["-loop", "1", "-framerate", f"{fps:.6f}", "-i", str(png)]
        # 인물이 자리를 비운 뒤 장표가 나타나고, 장표가 사라진 뒤 인물이 돌아온다.
        fi, fo = a + d * 0.5, b - d * 0.5
        graph.append(f"[{3 + n}:v]format=rgba,fade=t=in:st={fi:.3f}:d={d * 0.5:.3f}:alpha=1,fade=t=out:st={fo - d * 0.5:.3f}:d={d * 0.5:.3f}:alpha=1[sl{n}]")
        graph.append(f"[{last}][sl{n}]overlay=0:0:enable='between(t,{fi:.3f},{fo:.3f})'[bg{n + 1}]")
        last = f"bg{n + 1}"
        if spans and a - spans[-1][1] < d * 2:  # 장표가 바로 이어지면 인물은 제자리에 둔다
            spans[-1][1] = b
        else:
            spans.append([a, b])
    move = "+".join(_ramp(a, b, d) for a, b in spans) or "0"
    x = f"{xa:.1f}+({xb - xa:.1f})*({move})" if abs(xb - xa) > 1 else f"{xa:.1f}"
    graph.append(f"[{last}][person]overlay=x='{x}':y={y}:eval=frame:shortest=1,setsar=1[stage]")
    return inputs, ";".join(graph), {"mode": "layout", "slides": len(slides), "person_cx": person["cx"]}
