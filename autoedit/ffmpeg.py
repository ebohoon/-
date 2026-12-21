"""FFmpeg/ffprobe 래퍼. 모든 출력은 safe_output() 을 거쳐 원본 덮어쓰기를 막는다."""

from __future__ import annotations

import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path


class FFmpegError(RuntimeError):
    pass


class UnsafeOutputError(RuntimeError):
    """원본 영상이나 입력 폴더에 쓰려는 시도."""


_protected_dirs: set[Path] = set()
_protected_files: set[Path] = set()


def protect(directory: Path | None = None, file: Path | None = None) -> None:
    if directory is not None:
        _protected_dirs.add(Path(directory).resolve())
    if file is not None:
        _protected_files.add(Path(file).resolve())


def safe_output(path: str | Path) -> Path:
    """쓰기 대상이 원본/입력 폴더가 아님을 확인하고 상위 폴더를 만든다."""
    p = Path(path).resolve()
    if p in _protected_files:
        raise UnsafeOutputError(f"원본 영상은 덮어쓸 수 없습니다: {p}")
    for d in _protected_dirs:
        if p == d or d in p.parents:
            raise UnsafeOutputError(f"입력 폴더에는 쓸 수 없습니다: {p}")
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def run(args: list[str], *, capture: bool = True) -> subprocess.CompletedProcess:
    proc = subprocess.run(args, capture_output=capture, text=True, errors="replace")
    if proc.returncode != 0:
        tail = "\n".join((proc.stderr or "").strip().splitlines()[-15:])
        raise FFmpegError(f"{args[0]} 실패 (exit {proc.returncode})\n{tail}")
    return proc


def ffmpeg(args: list[str], output: str | Path | None = None) -> subprocess.CompletedProcess:
    """ffmpeg 실행. output 을 주면 임시 파일에 쓴 뒤 교체한다(중단돼도 반쪽 파일이 남지 않음)."""
    cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", *args]
    if output is None:
        return run(cmd)
    out = safe_output(output)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    try:
        proc = run([*cmd, str(tmp)])
        os.replace(tmp, out)
        return proc
    finally:
        tmp.unlink(missing_ok=True)


def probe(path: str | Path) -> dict:
    """영상 정보. width/height 는 회전 메타데이터를 반영한 표시 크기."""
    proc = run(
        ["ffprobe", "-v", "error", "-print_format", "json", "-show_format", "-show_streams", str(path)]
    )
    data = json.loads(proc.stdout)
    v = next((s for s in data["streams"] if s["codec_type"] == "video"), None)
    a = next((s for s in data["streams"] if s["codec_type"] == "audio"), None)
    if v is None:
        raise FFmpegError(f"비디오 스트림이 없습니다: {path}")
    rate = v.get("avg_frame_rate") or v.get("r_frame_rate") or "30/1"
    fps = float(Fraction(rate)) if not rate.startswith("0") else float(Fraction(v["r_frame_rate"]))
    width, height = int(v["width"]), int(v["height"])
    rotation = 0
    for sd in v.get("side_data_list", []):
        if "rotation" in sd:
            rotation = int(sd["rotation"])
    if abs(rotation) in (90, 270):
        width, height = height, width
    duration = float(data["format"].get("duration") or v.get("duration") or 0)
    return {
        "duration": duration,
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "has_audio": a is not None,
        "video_codec": v.get("codec_name"),
        "audio_codec": a.get("codec_name") if a else None,
    }


def even(n: float) -> int:
    return max(2, int(round(n / 2)) * 2)
