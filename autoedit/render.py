"""[10] 플랫폼별 렌더링. 미리보기(저해상도)와 최종본이 같은 경로를 쓴다.

픽셀·오디오 처리는 FFmpeg, 디자인 레이어(자막·타이틀)는 FFmpeg(ASS) 또는 Remotion 이 맡는다.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
from pathlib import Path

from . import compose
from . import ffmpeg as ff
from .captions import cues_for, resolve_font, to_ass, to_srt
from .config import PlatformCfg
from .metadata import short_text, upload_text
from .project import Project, slugify
from .reframe import reframe_filter

log = logging.getLogger("autoedit.render")


def _esc_filter_path(p: Path) -> str:
    return str(p).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")


def _jobs(proj: Project, platforms: dict[str, PlatformCfg]) -> list[dict]:
    """렌더링할 (플랫폼 × 클립) 목록."""
    edl = proj.read("edl.json")
    meta = proj.read("metadata.json", {}) or {}
    jobs = []
    for name, pf in platforms.items():
        if not pf.enabled:
            continue
        if pf.kind == "longform":
            jobs.append({"platform": name, "pf": pf, "id": "longform", "start": 0.0, "end": edl["duration"], "title": meta.get("title", proj.id)})
            continue
        for s in proj.read("shorts.json", []):
            if not s.get("selected", True):
                continue
            end = min(s["end"], edl["duration"])
            if pf.max_duration and end - s["start"] > pf.max_duration:
                log.warning("%s: %s 는 %.0f초 제한을 넘어 건너뜁니다", name, s["id"], pf.max_duration)
                continue
            title = meta.get("shorts", {}).get(s["id"], {}).get("title") or s["title"]
            jobs.append({"platform": name, "pf": pf, "id": s["id"], "start": s["start"], "end": end, "title": title, "bar": s["title"]})
    return jobs


def _scaled(pf: PlatformCfg, height: int | None) -> tuple[int, int]:
    if not height:
        return pf.width, pf.height
    return ff.even(pf.width * height / pf.height), ff.even(height)


def render_clip(proj: Project, job: dict, out: Path, *, preview: bool = False) -> dict:
    cfg, style = proj.cfg, proj.cfg.style_cfg
    pf: PlatformCfg = job["pf"]
    info = ff.probe(proj.p("edited.mp4"))
    w, h = _scaled(pf, cfg.render.preview_height if preview and pf.kind == "longform" else (cfg.render.preview_height * 16 // 9 if preview else None))
    fps = pf.fps or info["fps"]
    start, end = job["start"], job["end"]
    work = proj.p("render") / f"{job['platform']}_{job['id']}{'_preview' if preview else ''}"
    work.mkdir(parents=True, exist_ok=True)

    words = proj.read("transcript_edited.json")["words"]
    keywords = (proj.read("keywords.json") or {}).get("keywords", [])
    cues = cues_for(words, keywords, style, pf.kind, start, end if pf.kind == "short" else None)

    # 1) 화면 구성: 레이아웃 합성(배경 제거) 또는 원본 화면 그대로
    layout = cfg.layout.enabled and proj.p("alpha.mp4").exists()
    inputs = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(proj.p("edited.mp4"))]
    if layout:
        inputs, graph, stats = compose.stage(proj, pf.kind, w, h, fps, start, end, work)
        vf = "[stage]null"
    elif pf.kind == "short":
        vf, stats = reframe_filter(
            proj.p("edited.mp4"), start, end, info["width"], info["height"], fps,
            w, h, cfg.reframe, cfg.path("models_dir"), work / "crop.cmd",
        )
        vf = f"fps={fps},{vf},setsar=1"
    else:
        # 비율이 다르면 잘라내지 않고 여백을 둔다(롱폼은 화면 정보를 보존).
        vf = f"fps={fps},scale={w}:{h}:force_original_aspect_ratio=decrease:flags=lanczos,pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1"
        stats = {"mode": "fit"}

    use_remotion = cfg.render.renderer == "remotion" and not preview
    bar = job.get("bar", "") if pf.kind == "short" else ""
    if not use_remotion:
        ass = work / "captions.ass"
        boxed = [(a - start, b - start) for a, b in stats.get("footage", [])]
        ass.write_text(to_ass(cues, style, w, h, pf.kind, pf.safe_bottom, bar, boxed), encoding="utf-8")
        vf += f",subtitles='{_esc_filter_path(ass)}'"

    enc = (
        ["-c:v", "libx264", "-preset", "ultrafast", "-crf", "30"]
        if preview
        else ["-c:v", "libx264", "-preset", pf.preset, "-crf", str(pf.crf if not use_remotion else 14)]
    )
    target = work / "base.mp4" if use_remotion else out
    ff.ffmpeg(
        [
            *inputs,
            *(["-filter_complex", f"{graph};{vf}[vout]", "-map", "[vout]", "-map", "0:a", "-t", f"{end - start:.3f}"] if layout else ["-vf", vf]),
            *enc, "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k" if preview else cfg.audio.bitrate, "-ar", "48000",
            "-movflags", "+faststart",
        ],
        target,
    )
    if use_remotion:
        _remotion(proj, target, out, cues, w, h, fps, end - start, pf, bar)
    return {"file": str(out), "width": w, "height": h, "duration": round(end - start, 2), "reframe": stats}


def _remotion(proj: Project, base: Path, out: Path, cues: list[dict], w: int, h: int, fps: float, duration: float, pf: PlatformCfg, title: str) -> None:
    """Remotion 으로 자막·타이틀 레이어를 합성한다."""
    rc = proj.cfg.render
    rdir = proj.cfg.root / rc.remotion_dir
    if not (rdir / "node_modules").exists():
        raise RuntimeError(f"Remotion 의존성이 없습니다: cd {rdir} && npm install")
    style = proj.cfg.style_cfg
    cs = style.caption_short if pf.kind == "short" else style.caption
    props = {
        "videoSrc": base.name,
        "width": w, "height": h, "fps": fps,
        "durationInFrames": max(1, round(duration * fps)),
        "cues": cues if cs.enabled else [],
        "title": title if (pf.kind == "short" and style.title_bar.enabled) else "",
        "safeBottom": pf.safe_bottom,
        "style": {**style.model_dump(exclude={"caption", "caption_short"}), "caption": cs.model_dump(), "font_family": resolve_font(style)},
    }
    props_path = base.parent / "props.json"
    props_path.write_text(json.dumps(props, ensure_ascii=False), encoding="utf-8")
    out = ff.safe_output(out)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    cmd = [
        "npx", "remotion", "render", "src/index.ts", "Captioned", str(tmp),
        f"--props={props_path}", f"--public-dir={base.parent}",
        "--codec=h264", f"--crf={pf.crf}", "--log=error",
    ]
    if rc.browser_executable:
        cmd.append(f"--browser-executable={rc.browser_executable}")
    if rc.concurrency:
        cmd.append(f"--concurrency={rc.concurrency}")
    try:
        proc = subprocess.run(cmd, cwd=rdir, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError("Remotion 렌더링 실패\n" + (proc.stderr or proc.stdout)[-2000:])
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)


def preview(proj: Project) -> list[dict]:
    """최종 검수용 저해상도 미리보기."""
    out_dir = proj.p("previews")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    results, seen = [], set()
    for job in _jobs(proj, proj.cfg.render.platforms):
        # 같은 클립은 플랫폼이 달라도 미리보기 한 번이면 충분하다(자막 안전영역이 가장 큰 쪽 기준).
        key = (job["pf"].kind, job["id"])
        if key in seen:
            continue
        seen.add(key)
        res = render_clip(proj, job, out_dir / f"{job['id']}.mp4", preview=True)
        results.append({"id": job["id"], "kind": job["pf"].kind, "file": f"{job['id']}.mp4", "title": job["title"], **{k: res[k] for k in ("duration", "reframe")}})
    proj.write("previews.json", results)
    proj.mark("preview")
    return results


def render(proj: Project, only: list[str] | None = None) -> list[dict]:
    """최종 렌더링. 결과는 output/<프로젝트>/<플랫폼>/ 에 저장한다."""
    cfg = proj.cfg
    platforms = {k: v for k, v in cfg.render.platforms.items() if not only or k in only}
    meta = proj.read("metadata.json", {}) or {}
    results = []
    for job in _jobs(proj, platforms):
        name = slugify(job["title"])[:60] if job["id"] != "longform" else proj.id
        stem = f"{proj.id}_{job['id']}_{name}" if job["id"] != "longform" else proj.id
        out = proj.output_dir / job["platform"] / f"{stem}.mp4"
        res = render_clip(proj, job, out)
        if job["id"] == "longform":
            ff.safe_output(out.with_suffix(".srt")).write_text(to_srt(proj.read("captions.json")["cues"]), encoding="utf-8")
            ff.safe_output(out.with_suffix(".txt")).write_text(upload_text(meta, cfg.metadata.description_footer), encoding="utf-8")
        elif job["id"] in meta.get("shorts", {}):
            ff.safe_output(out.with_suffix(".txt")).write_text(short_text(meta["shorts"][job["id"]]), encoding="utf-8")
        results.append({"platform": job["platform"], "id": job["id"], **res})
        log.info("렌더 완료: %s", out)
    proj.write("render.json", results)
    if not only:
        proj.mark("render")
    return results
