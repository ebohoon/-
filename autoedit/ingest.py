"""[1] 입력 폴더의 원본 영상 인식 + 검수용 프록시 생성. 원본은 읽기만 한다."""

from __future__ import annotations

import time
from pathlib import Path

from . import ffmpeg as ff
from .config import Config
from .project import Project


def scan(cfg: Config) -> list[Path]:
    """입력 폴더에서 영상 파일을 찾는다(복사 중인 파일 제외)."""
    cfg.input_dir.mkdir(parents=True, exist_ok=True)
    exts = {e.lower() for e in cfg.ingest.extensions}
    now = time.time()
    found = []
    for p in sorted(cfg.input_dir.rglob("*")):
        if not p.is_file() or p.name.startswith(".") or p.suffix.lower() not in exts:
            continue
        if now - p.stat().st_mtime < cfg.ingest.stable_seconds:
            continue  # 아직 복사/녹화 중일 수 있다
        found.append(p)
    return found


def pending(cfg: Config) -> list[Path]:
    """아직 분석되지 않은 영상."""
    known = {p.state.get("source") for p in Project.all(cfg) if p.done("detect")}
    return [p for p in scan(cfg) if str(p.resolve()) not in known]


def ingest(cfg: Config, source: Path) -> Project:
    source = Path(source)
    if not source.exists():
        raise FileNotFoundError(source)
    ff.protect(file=source)
    proj = Project.create(cfg, source)
    if proj.done("ingest"):
        return proj
    info = ff.probe(source)
    if not info["has_audio"]:
        raise ValueError(f"오디오가 없는 영상은 처리할 수 없습니다: {source.name}")
    proj.state["probe"] = info
    make_proxy(proj)
    proj.mark("ingest")
    return proj


def make_proxy(proj: Project) -> Path:
    """브라우저 검수용 저해상도 H.264. 1초마다 키프레임을 넣어 탐색이 빠르다."""
    out = proj.p("proxy.mp4")
    h = min(proj.cfg.ingest.proxy_height, proj.info["height"])
    fps = min(proj.info["fps"], 30)
    ff.ffmpeg(
        [
            "-i", str(proj.source),
            "-vf", f"scale=-2:{ff.even(h)},fps={fps}",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "28",
            "-g", str(int(round(fps))), "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "96k", "-ac", "2",
            "-movflags", "+faststart",
        ],
        out,
    )
    return out
