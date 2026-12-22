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

## 00:40 | [C] 지능이 무료가 되면 **판단**이 비싸진다     ← 풀스크린 문장(인물이 잠시 사라진다)
## 00:52 | [D: city.mp4] 화면 설명(선택)                 ← 자료 영상·이미지. {assets} 폴더의 파일
> 출처: Pexels / 촬영자                                  ← D 에서는 화면 왼쪽 아래에 표시된다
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
            title = title.strip()
            cur = {"layout": "B", "start": round(start, 3), "end": None, "title": title, "bullets": [], "note": ""}
            tag = re.match(r"\[\s*([CD])\s*(?::\s*([^\]]+))?\]\s*(.*)", title, flags=re.I)
            if tag:
                cur.update(layout=tag.group(1).upper(), title=tag.group(3).strip())
                if cur["layout"] == "D":
                    cur["file"] = (tag.group(2) or "").strip()
                    if not cur["file"]:
                        warnings.append(f"[D: 파일명] 형식이 아닙니다: {line}")
                        cur = None
                        continue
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
        ff.safe_output(path).write_text(TEMPLATE.format(id=proj.id, assets=proj.cfg.paths.assets_dir, sec=proj.cfg.layout.slide_seconds, sentences=lines), encoding="utf-8")
    slides, warnings = parse_slides(path.read_text(encoding="utf-8"), words, duration, proj.cfg.layout.slide_seconds)
    assets = proj.cfg.path("assets_dir")
    for s in list(slides):
        if s["layout"] != "D":
            continue
        f = Path(s["file"]) if Path(s["file"]).is_absolute() else assets / s["file"]
        if not f.exists():
            warnings.append(f"자료 파일이 없어 건너뜁니다: {f}")
            slides.remove(s)
        else:
            s["file"] = str(f)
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


def draw_slide(style: StyleCfg, slide: dict, w: int, h: int, kind: str, out: Path, geom: dict | None = None, base: Path | None = None) -> Path:
    """장표 한 장(투명 배경). 상자 없이 글자와 가는 선만 쓴다.

    geom 으로 위치·크기를 바꾸고 base(배경 이미지) 위에 그리면 카드뉴스가 된다.
    """
    from PIL import Image, ImageDraw

    L, B = style.layout, style.brand
    short = kind == "short"
    g = {
        "x": L.short_slide_x if short else L.slide_x, "y": L.short_slide_y if short else L.slide_y,
        "width": L.short_slide_width if short else L.slide_width,
        "title": L.short_title_size if short else L.title_size,
        "body": L.short_body_size if short else L.body_size,
        "note": L.short_note_size if short else L.note_size,
        **(geom or {}),
    }
    x0, y, width = g["x"] * w, g["y"] * h, g["width"] * w
    title_px, body_px, note_px = g["title"] * h, g["body"] * h, g["note"] * h

    img = Image.open(base).convert("RGBA") if base else Image.new("RGBA", (w, h), (0, 0, 0, 0))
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


def draw_statement(style: StyleCfg, slide: dict, w: int, h: int, kind: str, bg: Path, out: Path, size: float | None = None) -> Path:
    """C: 화면 가운데 큰 문장 하나(불투명 배경)."""
    from PIL import Image, ImageDraw

    L, B = style.layout, style.brand
    short = kind == "short"
    px = (size or (L.short_statement_size if short else L.statement_size)) * h
    width = (L.short_statement_width if short else L.statement_width) * w
    img = Image.open(bg).convert("RGBA")
    d = ImageDraw.Draw(img)
    font = _font(style, px, True)
    lines = _wrap(d, slide["title"], font, font, width)
    note = _font(style, px * 0.36, False)
    space = d.textlength(" ", font=font)
    total = len(lines) * px * 1.32 + (px * 1.1 if slide.get("note") else 0)
    y = (h - total) / 2 - px * 0.35
    rule = max(2, round(h * 0.004))
    d.rectangle([w / 2 - px * 0.5, y - px * 0.55, w / 2 + px * 0.5, y - px * 0.55 + rule], fill=_rgb(B.accent))
    for line in lines:
        lw = sum(d.textlength(t, font=font) for t, _ in line) + space * (len(line) - 1)
        x = (w - lw) / 2
        for tok, hl in line:
            d.text((x, y), tok, font=font, fill=_rgb(B.accent if hl else B.text))
            x += d.textlength(tok, font=font) + space
        y += px * 1.32
    if slide.get("note"):
        y += px * 0.3
        d.text(((w - d.textlength(slide["note"], font=note)) / 2, y), slide["note"], font=note, fill=_rgb(B.muted))
    img.save(ff.safe_output(out))
    return out


def draw_credit(style: StyleCfg, slide: dict, w: int, h: int, kind: str, out: Path) -> Path:
    """D: 자료 화면 왼쪽 아래의 설명·출처(투명 배경, 아래쪽만 살짝 어둡게)."""
    from PIL import Image, ImageDraw

    short = kind == "short"
    px = (style.layout.short_note_size if short else style.layout.note_size) * h * 1.25
    img = np.zeros((h, w, 4), np.uint8)
    band = int(h * 0.30)
    img[h - band :, :, 3] = (np.linspace(0, 1, band) ** 1.6 * 150).astype(np.uint8)[:, None]
    img = Image.fromarray(img, "RGBA")
    d = ImageDraw.Draw(img)
    x, y = w * 0.05, h * (0.80 if short else 0.90)
    if slide.get("title"):
        d.text((x, y - px * 1.6), slide["title"], font=_font(style, px * 1.15, True), fill=_rgb(style.brand.text))
    if slide.get("note"):
        d.text((x, y), slide["note"], font=_font(style, px * 0.85, False), fill=_rgb(style.brand.muted))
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
        "[pv][pam]alphamerge[person]",
        "[2:v]format=yuv420p,setsar=1[bg0]",
    ]
    # 인물이 원본 프레임 옆면에 닿아 있으면(어깨가 잘린 구도) 잘린 면이 직선으로 보인다. 그쪽만 흐리게 지운다.
    feather = [side for side, hit in (("left", person.get("left", 0.5) < 0.03), ("right", person.get("right", 0.5) > 0.97)) if hit]
    n_in = 3
    if feather:
        from PIL import Image

        ramp = np.ones(pw, np.float32)
        k = max(2, int(pw * 0.09))
        if "left" in feather:
            ramp[:k] = np.linspace(0, 1, k) ** 1.5
        if "right" in feather:
            ramp[-k:] = np.linspace(1, 0, k) ** 1.5
        Image.fromarray(np.tile((ramp * 255).astype(np.uint8), (ph, 1)), "L").save(ff.safe_output(work / "feather.png"))
        inputs += ["-loop", "1", "-framerate", f"{fps:.6f}", "-i", str(work / "feather.png")]
        graph.append(f"[{n_in}:v]format=gray[fe];[pa][fe]blend=all_mode=multiply:shortest=1[pam]")
        n_in += 1
    else:
        graph.append("[pa]null[pam]")
    last, spans, top = "bg0", [], []
    half = d * 0.5

    def fades(a: float, b: float) -> str:
        return f"fade=t=in:st={a:.3f}:d={half:.3f}:alpha=1,fade=t=out:st={b - half:.3f}:d={half:.3f}:alpha=1"

    for n, s in enumerate(slides):
        a, b = max(0.0, s["start"] - start), min(dur, s["end"] - start)
        still = ["-loop", "1", "-framerate", f"{fps:.6f}", "-i"]
        if s["layout"] == "B":
            inputs += [*still, str(draw_slide(style, s, w, h, kind, work / f"{s['id']}.png"))]
            # 인물이 자리를 비운 뒤 장표가 나타나고, 장표가 사라진 뒤 인물이 돌아온다.
            fi, fo = a + half, b - half
            graph.append(f"[{n_in}:v]format=rgba,{fades(fi, fo)}[sl{n}]")
            graph.append(f"[{last}][sl{n}]overlay=0:0:enable='between(t,{fi:.3f},{fo:.3f})'[bg{n + 1}]")
            last = f"bg{n + 1}"
            n_in += 1
            if spans and a - spans[-1][1] < d * 2:  # 장표가 바로 이어지면 인물은 제자리에 둔다
                spans[-1][1] = b
            else:
                spans.append([a, b])
        elif s["layout"] == "C":
            inputs += [*still, str(draw_statement(style, s, w, h, kind, bg, work / f"{s['id']}.png"))]
            graph.append(f"[{n_in}:v]format=rgba,{fades(a, b)}[top{n}]")
            top.append((f"top{n}", a, b))
            n_in += 1
        else:  # D: 자료 영상·이미지가 화면을 채운다. 소리는 내레이션만 쓴다.
            cover = f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,crop={w}:{h},setsar=1"
            src = Path(s["file"])
            if src.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp"):
                inputs += [*still, str(src)]
                graph.append(f"[{n_in}:v]{cover},format=rgba,{fades(a, b)}[top{n}]")
            else:
                inputs += ["-t", f"{b - a:.3f}", "-i", str(src)]
                # 자료가 장면보다 짧으면 마지막 프레임에서 멈춘다.
                graph.append(
                    f"[{n_in}:v]fps={fps},{cover},tpad=stop_mode=clone:stop_duration={b - a:.3f},"
                    f"setpts=PTS-STARTPTS+{a:.3f}/TB,format=rgba,{fades(a, b)}[top{n}]"
                )
            top.append((f"top{n}", a, b))
            n_in += 1
            if s.get("title") or s.get("note"):
                inputs += [*still, str(draw_credit(style, s, w, h, kind, work / f"{s['id']}.png"))]
                graph.append(f"[{n_in}:v]format=rgba,{fades(a, b)}[cr{n}]")
                top.append((f"cr{n}", a, b))
                n_in += 1
    move = "+".join(_ramp(a, b, d) for a, b in spans) or "0"
    x = f"{xa:.1f}+({xb - xa:.1f})*({move})" if abs(xb - xa) > 1 else f"{xa:.1f}"
    graph.append(f"[{last}][person]overlay=x='{x}':y={y}:eval=frame:shortest=1[st0]")
    for k, (label, a, b) in enumerate(top):
        graph.append(f"[st{k}][{label}]overlay=0:0:eof_action=pass:enable='between(t,{a:.3f},{b:.3f})'[st{k + 1}]")
    graph.append(f"[st{len(top)}]setsar=1[stage]")
    return inputs, ";".join(graph), {"mode": "layout", "slides": len(slides), "layouts": sorted({"A", *(s["layout"] for s in slides)}), "person_cx": person["cx"],
        "footage": [[s["start"], s["end"]] for s in slides if s["layout"] == "D"]}


# ---------------------------------------------------------------- 썸네일


def thumbnail(proj: Project, text: str | None = None, at: float | None = None, out: Path | None = None) -> Path:
    """브랜드 배경 + 배경을 지운 인물 + 큰 문구. 레이아웃이 켜진 프로젝트에서만 쓸 수 있다."""
    from PIL import Image, ImageDraw

    if not proj.p("alpha.mp4").exists():
        raise RuntimeError("배경 제거 결과가 없습니다. layout.enabled: true 로 build 한 뒤 실행하세요.")
    style = proj.cfg.style_cfg
    W, H = 1280, 720
    meta = proj.read("metadata.json", {}) or {}
    text = text or meta.get("thumbnail_text") or meta.get("title") or proj.id
    edl = proj.read("edl.json")
    at = min(at if at is not None else edl["duration"] * 0.3, edl["duration"] - 0.2)
    work = proj.p("render") / "thumbnail"
    work.mkdir(parents=True, exist_ok=True)

    def grab(src: str, name: str, fmt: str) -> Image.Image:
        ff.ffmpeg(["-ss", f"{at:.3f}", "-i", str(proj.p(src)), "-frames:v", "1", "-vf", f"format={fmt}"], work / name)
        return Image.open(work / name)

    person = grab("edited.mp4", "frame.png", "rgb24").convert("RGBA")
    st = (proj.read("matte.json", {}) or {}).get("person", {})
    alpha = np.array(grab("alpha.mp4", "alpha.png", "gray").convert("L"), np.float32)
    k = max(2, int(alpha.shape[1] * 0.09))  # 프레임 옆면에 잘린 어깨는 흐리게 지운다
    if st.get("left", 0.5) < 0.03:
        alpha[:, :k] *= np.linspace(0, 1, k) ** 1.5
    if st.get("right", 0.5) > 0.97:
        alpha[:, -k:] *= np.linspace(1, 0, k) ** 1.5
    person.putalpha(Image.fromarray(alpha.astype(np.uint8), "L"))
    # 머리 꼭대기가 위에서 8% 에 오도록 키우고, 인물 중심을 화면 오른쪽 72% 지점에 둔다.
    scale = (0.92 * H) / (person.height * max(0.2, 1 - st.get("top", 0.0)))
    person = person.resize((round(person.width * scale), round(person.height * scale)), Image.LANCZOS)
    img = Image.open(draw_background(style, W, H, work / "background.png")).convert("RGBA")
    img.alpha_composite(person, (round(0.72 * W - st.get("cx", 0.5) * person.width), H - person.height)) if person.height <= H else img.alpha_composite(
        person.crop((0, 0, person.width, H)), (round(0.72 * W - st.get("cx", 0.5) * person.width), 0)
    )
    d = ImageDraw.Draw(img)
    x0, width = 0.06 * W, 0.50 * W
    size = 0.135 * H
    while True:  # 세 줄 안에 들어올 때까지 글자를 줄인다
        font = _font(style, size, True)
        lines = _wrap(d, text, font, font, width)
        if len(lines) <= 3 or size < 0.07 * H:
            break
        size *= 0.92
    y = (H - len(lines) * size * 1.22) / 2
    d.rectangle([x0, y - size * 0.35, x0 + size * 0.9, y - size * 0.35 + 6], fill=_rgb(style.brand.accent))
    space = d.textlength(" ", font=font)
    for line in lines:
        x = x0
        for tok, hl in line:
            d.text((x, y), tok, font=font, fill=_rgb(style.brand.accent if hl else style.brand.text), stroke_width=3, stroke_fill=_rgb(style.brand.background_edge))
            x += d.textlength(tok, font=font) + space
        y += size * 1.22
    out = ff.safe_output(out or proj.output_dir / "youtube" / f"{proj.id}_thumbnail.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(out)
    return out


# ---------------------------------------------------------------- 카드뉴스·장표 초안


def cards(proj: Project) -> list[Path]:
    """인스타그램 카드뉴스(1080×1350). 표지 + 장표(B)·문장(C)을 같은 브랜드 양식으로 다시 그린다."""
    from PIL import Image, ImageDraw

    style = proj.cfg.style_cfg
    W, H = 1080, 1350
    slides = [s for s in (proj.read("scenes.json", {}) or {}).get("slides", []) if s["layout"] in ("B", "C")]
    if not slides:
        raise RuntimeError("장표가 없습니다. slides.md 에 장표를 쓰고 build --from scenes 를 실행하세요.")
    meta = proj.read("metadata.json", {}) or {}
    out_dir = proj.output_dir / "instagram_cards"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = proj.p("render") / "cards"
    work.mkdir(parents=True, exist_ok=True)
    bg = draw_background(style, W, H, work / "background.png")
    cover = {"layout": "C", "title": meta.get("title") or proj.id, "note": proj.cfg.metadata.channel_name}
    geom = {"x": 0.09, "y": 0.26, "width": 0.82, "title": 0.066, "body": 0.040, "note": 0.022}
    files = []
    for n, s in enumerate([cover, *slides], 1):
        out = out_dir / f"{n:02d}.png"
        if s["layout"] == "C":
            draw_statement(style, s, W, H, "short", bg, out, size=0.072)
        else:
            draw_slide(style, s, W, H, "short", out, geom=geom, base=bg)
        img = Image.open(out).convert("RGB")
        d = ImageDraw.Draw(img)
        d.text((W * 0.09, H * 0.93), f"{n} / {len(slides) + 1}", font=_font(style, H * 0.017, False), fill=_rgb(style.brand.muted))
        img.save(out)
        files.append(out)
    return files


def draft_slides(proj: Project) -> str | None:
    """LLM 으로 slides.md 초안을 만든다(llm.provider 가 켜져 있을 때). 사람은 고치기만 하면 된다."""
    from pydantic import BaseModel, Field

    from . import llm

    class Scene(BaseModel):
        layout: str = Field(description="B(장표) 또는 C(풀스크린 문장)")
        quote: str = Field(description="이 장면이 시작될 때 화자가 실제로 말하는 문구. 대본에 있는 그대로 3~6어절")
        title: str = Field(description="B: 장표 제목(20자 이내). C: 화면에 띄울 핵심 문장(24자 이내). 강조할 한 단어는 **로 감싼다")
        bullets: list[str] = Field(default_factory=list, description="B 만. 2~3개, 각 22자 이내")

    class Draft(BaseModel):
        scenes: list[Scene]

    words = proj.read("transcript_edited.json")["words"]
    duration = proj.read("edl.json")["duration"]
    sents = split_sentences(words)
    transcript = "\n".join(f"[{int(s['start'] // 60):02d}:{int(s['start'] % 60):02d}] {s['text']}" for s in sents)
    count = max(2, round(duration / 45))
    system = (
        "당신은 지식·인사이트 영상의 편집 구성을 돕는다. 화자의 말을 바꾸거나 대본에 없는 사실·수치를 만들지 않는다. "
        "화면은 미니멀하다: 장표는 화자가 구조(목록·대비·단계)를 설명할 때만, 풀스크린 문장은 영상의 핵심 주장에만 쓴다."
    )
    prompt = (
        f"아래 대본에서 장표(B)와 풀스크린 문장(C)을 합쳐 {count}개 안팎으로 제안하라. C 는 전체의 1/4 이하.\n"
        "오프닝 15초에는 넣지 않는다. 장면 사이는 20초 이상 띄운다.\n\n" + transcript
    )
    res = llm.ask(proj.cfg.llm, system, prompt, Draft)
    if res is None:
        return None
    blocks = []
    for sc in res.scenes:
        if _find_phrase(words, sc.quote) is None:
            continue  # 대본에 없는 문구를 기준으로 삼은 장면은 버린다
        tag = "[C] " if sc.layout.upper().startswith("C") else ""
        blocks.append("\n".join([f'## "{sc.quote}" | {tag}{sc.title}', *(f"- {b}" for b in ([] if tag else sc.bullets[:3]))]))
    return "\n\n".join(blocks) + "\n" if blocks else None
