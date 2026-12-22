"""실행 환경 점검과 배경 제거 모델 비교. 촬영·편집용 PC 에서 직접 실행한다."""

from __future__ import annotations

import json
import os
import platform
import shutil
import subprocess
from pathlib import Path

from . import ffmpeg as ff
from .config import Config, MatteCfg


def _run(cmd: list[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _ram_gb() -> float | None:
    if platform.system() == "Windows":
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory"])
        return round(int(out) / 2**30, 1) if out.isdigit() else None
    try:
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except (ValueError, OSError):
        return None


def _gpus() -> list[dict]:
    out = _run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        name, _, mem = line.rpartition(",")
        if name and mem.strip().isdigit():
            gpus.append({"name": name.strip(), "vram_gb": round(int(mem) / 1024, 1), "vendor": "nvidia"})
    if not gpus and platform.system() == "Windows":
        # AdapterRAM 은 4GB 를 넘으면 부정확하다. 이름만 믿는다.
        out = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_VideoController).Name"])
        gpus = [{"name": n.strip(), "vram_gb": None, "vendor": "other"} for n in out.splitlines() if n.strip()]
    return gpus


def system_info() -> dict:
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
    except ImportError:
        providers = []
    cpu = platform.processor()
    if platform.system() == "Windows":
        cpu = _run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"]) or cpu
    encoders = _run(["ffmpeg", "-hide_banner", "-encoders"])
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu": cpu,
        "cores": os.cpu_count(),
        "ram_gb": _ram_gb(),
        "gpus": _gpus(),
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "hw_encoders": [e for e in ("h264_nvenc", "h264_amf", "h264_qsv") if e in encoders],
        "onnx_providers": providers,
    }


def recommend(info: dict) -> list[str]:
    """사양에 맞는 설정 제안. 실제 속도는 matte-test 로 확인한다."""
    out = []
    nvidia = next((g for g in info["gpus"] if g["vendor"] == "nvidia"), None)
    accel = [p for p in info["onnx_providers"] if p in ("CUDAExecutionProvider", "DmlExecutionProvider")]
    if nvidia and (nvidia["vram_gb"] or 0) >= 6:
        out.append("transcribe: model large-v3, device cuda")
        out.append("matte: model rvm, rvm_variant resnet50 (경계가 더 깔끔). 비교용으로 birefnet 도 시험해 볼 만하다")
    elif nvidia:
        out.append("transcribe: model medium, device cuda (VRAM 6GB 미만)")
        out.append("matte: model rvm, rvm_variant mobilenetv3")
    elif info["gpus"]:
        out.append("transcribe: model medium, device cpu (faster-whisper 는 NVIDIA 만 GPU 가속)")
        out.append("matte: model rvm, rvm_variant mobilenetv3, device dml")
    else:
        out.append("transcribe: model medium 또는 small, device cpu")
        out.append("matte: model rvm, rvm_variant mobilenetv3, device cpu (1080p 기준 실시간의 1/3~1/2 속도 예상)")
    if info["gpus"] and not accel:
        pkg = "onnxruntime-gpu" if nvidia else "onnxruntime-directml"
        out.append(f"GPU 가 있지만 ONNX Runtime 이 CPU 만 씁니다 → pip uninstall -y onnxruntime && pip install {pkg}")
    if (info["ram_gb"] or 16) < 12:
        out.append("RAM 12GB 미만: 렌더링 중 다른 프로그램을 닫고, Remotion 렌더러 대신 ffmpeg 렌더러를 쓴다")
    return out


def matte_test(cfg: Config, source: Path, start: float, seconds: float, models: list[str]) -> list[dict]:
    """같은 구간을 여러 모델로 처리해 속도·안정성 수치와 합성 결과 영상을 만든다."""
    from . import compose
    from .matte import matte_video

    out_dir = cfg.workspace_dir / "_matte_test" / source.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    info = ff.probe(source)
    w, h = info["width"], info["height"]
    bg = compose.draw_background(cfg.style_cfg, w, h, out_dir / "background.png")
    variants = {
        "rvm_mobilenetv3": {"model": "rvm", "rvm_variant": "mobilenetv3"},
        "rvm_resnet50": {"model": "rvm", "rvm_variant": "resnet50"},
        "birefnet": {"model": "birefnet"},
        "mediapipe": {"model": "mediapipe"},
    }
    results = []
    for name in models:
        mc = MatteCfg(**{**cfg.matte.model_dump(), **variants[name]})
        alpha = out_dir / f"{name}_alpha.mp4"
        try:
            stats = matte_video(source, alpha, mc, cfg.path("models_dir"), start, seconds)
        except Exception as e:  # 한 모델이 실패해도 나머지는 비교한다
            results.append({"model": name, "error": str(e)[:200]})
            continue
        ff.ffmpeg(
            [
                "-ss", f"{start:.3f}", "-t", f"{seconds:.3f}", "-i", str(source), "-i", str(alpha), "-loop", "1", "-i", str(bg),
                "-filter_complex",
                "[0:v]setpts=PTS-STARTPTS,format=yuv420p[v];[1:v]setpts=PTS-STARTPTS,format=gray[a];[v][a]alphamerge[p];[2:v][p]overlay=shortest=1",
                "-an", "-c:v", "libx264", "-crf", "16", "-pix_fmt", "yuv420p",
            ],
            out_dir / f"{name}.mp4",
        )
        stats.update(model=name, realtime=round(stats["fps"] / info["fps"], 2), file=str(out_dir / f"{name}.mp4"))
        results.append(stats)
    ff.safe_output(out_dir / "results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results
