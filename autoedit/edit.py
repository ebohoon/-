"""[5] 승인된 컷 적용 + 음량 정규화 → edited.mp4 (원본은 읽기 전용 입력)."""

from __future__ import annotations

import json
import logging
import re
import shutil

from . import ffmpeg as ff
from .project import Project
from .timeline import TimeMap, apply_corrections, keeps_from_cuts, remap_words

log = logging.getLogger("autoedit.edit")


def approved_cuts(candidates: list[dict], review: dict, spoken_only: bool = False) -> list[tuple[float, float]]:
    """검수 결과를 컷 목록으로. 결정이 없는 후보는 default 를 따른다.

    spoken_only 면 무음 컷을 뺀, '말'을 지우는 컷만 돌려준다.
    """
    decisions = review.get("decisions", {})
    adjust = review.get("adjust", {})
    cuts = []
    for c in candidates:
        if decisions.get(c["id"], c["default"]) != "cut" or (spoken_only and c["type"] == "silence"):
            continue
        s, e = adjust.get(c["id"], (c["start"], c["end"]))
        cuts.append((float(s), float(e)))
    for m in review.get("manual", []):
        cuts.append((float(m["start"]), float(m["end"])))
    return cuts


def _audio_graph(keeps: list[tuple[float, float]], fade: float) -> tuple[str, str]:
    """구간별 atrim + 마이크로 페이드 → concat. (그래프, 출력 라벨)"""
    n = len(keeps)
    parts = [f"[0:a]aresample=48000,asetpts=PTS-STARTPTS,asplit={n}" + "".join(f"[a{i}]" for i in range(n))]
    for i, (s, e) in enumerate(keeps):
        d = e - s
        f = min(fade, d / 4)
        parts.append(
            f"[a{i}]atrim=start={s:.6f}:end={e:.6f},asetpts=PTS-STARTPTS,"
            f"afade=t=in:d={f:.4f},afade=t=out:st={d - f:.4f}:d={f:.4f}[s{i}]"
        )
    parts.append("".join(f"[s{i}]" for i in range(n)) + f"concat=n={n}:v=0:a=1[acut]")
    return ";\n".join(parts), "acut"


def _video_graph(keeps: list[tuple[float, float]], fps: float) -> str:
    # 프레임 중심이 구간 안에 있는지로 판정해 부동소수 오차를 피한다.
    half = 0.5 / fps
    expr = "+".join(f"gte(t,{s - half:.6f})*lt(t,{e - half:.6f})" for s, e in keeps)
    return f"[0:v]fps={fps},setpts=PTS-STARTPTS,select='{expr}',setpts=N/FRAME_RATE/TB,format=yuv420p[vout]"


def _loudnorm(a) -> str:
    return f"loudnorm=I={a.target_lufs}:TP={a.true_peak}:LRA={a.lra}"


def measure_loudness(source: str, graph: str, label: str, a, script_path) -> dict | None:
    """2-pass 정규화의 1패스: 컷이 적용된 음성의 실제 음량을 잰다."""
    script_path.write_text(f"{graph};\n[{label}]{_loudnorm(a)}:print_format=json[aout]", encoding="utf-8")
    proc = ff.ffmpeg(
        ["-i", source, "-filter_complex_script", str(script_path), "-map", "[aout]", "-vn", "-f", "null", "-"]
    )
    m = re.search(r"\{[^{}]*\"input_i\"[^{}]*\}", proc.stderr, re.S)
    if not m:
        return None
    data = json.loads(m.group(0))
    # 완전 무음이면 -inf 가 나온다. 그 경우 정규화를 건너뛴다.
    if any("inf" in str(data[k]) for k in ("input_i", "input_tp", "input_thresh")):
        return None
    return data


def remap_transcript(proj: Project) -> list[dict]:
    """원본 대본(+자막 교정)을 편집본 타임라인으로 옮긴다. 영상은 건드리지 않는다."""
    edl = proj.read("edl.json")
    tm = TimeMap([(k["start"], k["end"]) for k in edl["keeps"]])
    words = apply_corrections(proj.read("transcript.json")["words"], proj.read("corrections.json", {}) or {})
    spoken = approved_cuts(proj.read("candidates.json", []), proj.read("review.json", {}) or {}, spoken_only=True)
    out = remap_words(words, tm, spoken)
    proj.write("transcript_edited.json", {"words": out})
    return out


def measure_output(path) -> float | None:
    """결과물의 실제 통합 음량(LUFS)."""
    proc = ff.ffmpeg(["-i", str(path), "-vn", "-af", "ebur128", "-f", "null", "-"])
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", proc.stderr)
    return float(m[-1]) if m else None


def edit(proj: Project) -> dict:
    cfg = proj.cfg
    ff.protect(file=proj.source)
    info = proj.info
    candidates = proj.read("candidates.json", [])
    review = proj.read("review.json", {})
    transcript = proj.read("transcript.json")

    keeps = keeps_from_cuts(approved_cuts(candidates, review), info["duration"], info["fps"], cfg.edit.min_keep)
    if not keeps:
        raise ValueError("남는 구간이 없습니다. 검수 결과를 확인하세요.")

    agraph, alabel = _audio_graph(keeps, cfg.edit.audio_fade_ms / 1000)
    if cfg.audio.denoise != "off":
        # 저역 웅웅거림을 자르고, 주파수별 잡음 바닥을 추정해 낮춘다. 정규화보다 먼저 해야 잡음이 함께 커지지 않는다.
        nr = {"light": 10, "strong": 18}[cfg.audio.denoise]
        agraph += f";\n[{alabel}]highpass=f=70,afftdn=nr={nr}:nf=-40:tn=1[adn]"
        alabel = "adn"
    script = ff.safe_output(proj.p("edit_filter.txt"))
    tail = "anull"
    loud = None
    if cfg.audio.normalize:
        loud = measure_loudness(str(proj.source), agraph, alabel, cfg.audio, script)
        if loud:
            tail = (
                f"{_loudnorm(cfg.audio)}:measured_I={loud['input_i']}:measured_TP={loud['input_tp']}"
                f":measured_LRA={loud['input_lra']}:measured_thresh={loud['input_thresh']}"
                f":offset={loud['target_offset']}:linear=true"
            )
    script.write_text(
        f"{_video_graph(keeps, info['fps'])};\n{agraph};\n[{alabel}]{tail},aresample=48000[aout]", encoding="utf-8"
    )
    ff.ffmpeg(
        [
            "-i", str(proj.source),
            "-filter_complex_script", str(script),
            "-map", "[vout]", "-map", "[aout]",
            "-c:v", "libx264", "-preset", cfg.edit.preset, "-crf", str(cfg.edit.crf),
            "-c:a", "aac", "-b:a", "256k",
            "-movflags", "+faststart",
        ],
        proj.p("edited.mp4"),
    )

    measured = measure_output(proj.p("edited.mp4"))
    if measured is not None and cfg.audio.normalize and abs(measured - cfg.audio.target_lufs) > 1.0:
        # 피크가 큰 음성은 True Peak 한도 때문에 목표 음량까지 올리지 못한다.
        log.warning("음량 %.1f LUFS (목표 %.1f). 피크 제한으로 목표에 못 미쳤습니다.", measured, cfg.audio.target_lufs)

    tm = TimeMap(keeps)
    edl = {
        "fps": info["fps"],
        "source_duration": info["duration"],
        "duration": round(tm.duration, 3),
        "removed": round(info["duration"] - tm.duration, 3),
        "keeps": [{"start": s, "end": e} for s, e in keeps],
        "loudness": {"input_lufs": float(loud["input_i"]) if loud else None, "output_lufs": measured},
    }
    proj.write("edl.json", edl)
    # 편집본이 바뀌면 이전 얼굴 추적 결과는 쓸 수 없다.
    shutil.rmtree(proj.p("render"), ignore_errors=True)
    remap_transcript(proj)
    proj.mark("edit")
    return edl
