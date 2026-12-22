"""인물 배경 제거(매팅). 편집본의 프레임마다 알파(0~255)를 구해 alpha.mp4 로 저장한다.

크로마키 없이 방에서 찍은 영상을 대상으로 한다. 모델은 모두 ONNX Runtime 으로 돌리므로
NVIDIA(CUDA)·AMD·Intel(DirectML)·CPU 어디서나 같은 코드가 동작한다.

- rvm       Robust Video Matting. 영상 전용(앞 프레임을 기억) → 프레임 간 떨림이 적다. GPL-3.0
- birefnet  BiRefNet-lite. 프레임을 따로 처리 → 경계는 선명하지만 느리고 떨릴 수 있다. MIT
- mediapipe Selfie Segmentation. 가장 가볍지만 경계가 거칠다. Apache-2.0
"""

from __future__ import annotations

import logging
import subprocess
import urllib.request
from pathlib import Path
from typing import Iterator

import numpy as np

from . import ffmpeg as ff
from .project import Project

log = logging.getLogger("autoedit.matte")

MODELS = {
    "rvm_mobilenetv3": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3_fp32.onnx",
    "rvm_resnet50": "https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_resnet50_fp32.onnx",
    "birefnet_lite": "https://huggingface.co/onnx-community/BiRefNet_lite-ONNX/resolve/main/onnx/model.onnx",
    "mediapipe_selfie": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
}


def model_path(name: str, models_dir: Path) -> Path:
    url = MODELS[name]
    path = models_dir / f"{name}{Path(url).suffix}"
    if not path.exists():
        models_dir.mkdir(parents=True, exist_ok=True)
        log.info("모델 내려받는 중: %s", name)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.replace(path)
    return path


def providers(device: str) -> list[str]:
    """auto: 쓸 수 있는 가장 빠른 장치. cuda(NVIDIA) → dml(Windows 의 모든 GPU) → cpu"""
    import onnxruntime as ort

    have = ort.get_available_providers()
    want = {
        "auto": ["CUDAExecutionProvider", "DmlExecutionProvider", "CoreMLExecutionProvider"],
        "cuda": ["CUDAExecutionProvider"],
        "dml": ["DmlExecutionProvider"],
        "cpu": [],
    }[device]
    return [p for p in want if p in have] + ["CPUExecutionProvider"]


def _session(path: Path, device: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=providers(device))


# ---------------------------------------------------------------- 백엔드
# 각 백엔드는 RGB uint8 (H, W, 3) 을 받아 알파 uint8 (H, W) 를 돌려준다.


class RVM:
    def __init__(self, cfg, models_dir: Path, height: int):
        self.sess = _session(model_path(f"rvm_{cfg.rvm_variant}", models_dir), cfg.device)
        # 모델 내부 저해상도 단계의 짧은 변이 약 288px 이 되게 맞춘다(논문 권장: 1080p 0.25, 720p 0.4).
        ratio = cfg.downsample_ratio or min(1.0, 288 / height)
        self.ratio = np.array([ratio], dtype=np.float32)
        self.rec = [np.zeros((1, 1, 1, 1), dtype=np.float32)] * 4

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        src = np.ascontiguousarray(frame.transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        feed = {"src": src, "downsample_ratio": self.ratio}
        feed.update({f"r{i + 1}i": r for i, r in enumerate(self.rec)})
        _, pha, *self.rec = self.sess.run(None, feed)
        return (pha[0, 0] * 255.0 + 0.5).astype(np.uint8)


class BiRefNet:
    MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(self, cfg, models_dir: Path, height: int):
        self.sess = _session(model_path("birefnet_lite", models_dir), cfg.device)
        self.name = self.sess.get_inputs()[0].name

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        h, w = frame.shape[:2]
        x = cv2.resize(frame, (1024, 1024), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        x = ((x - self.MEAN) / self.STD).transpose(2, 0, 1)[None]
        y = self.sess.run(None, {self.name: x})[-1][0, 0]
        if y.min() < 0 or y.max() > 1:
            y = 1 / (1 + np.exp(-y))
        return cv2.resize((y * 255.0 + 0.5).astype(np.uint8), (w, h), interpolation=cv2.INTER_LINEAR)


class MediaPipeSelfie:
    def __init__(self, cfg, models_dir: Path, height: int):
        import mediapipe as mp

        self.mp = mp
        opts = mp.tasks.vision.ImageSegmenterOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model_path("mediapipe_selfie", models_dir))),
            output_confidence_masks=True,
            output_category_mask=False,
        )
        self.seg = mp.tasks.vision.ImageSegmenter.create_from_options(opts)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        import cv2

        image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=np.ascontiguousarray(frame))
        bg = self.seg.segment(image).confidence_masks[0].numpy_view()  # 0번이 배경
        a = cv2.resize(1.0 - bg, (frame.shape[1], frame.shape[0]), interpolation=cv2.INTER_LINEAR)
        return (np.clip(a, 0, 1) * 255.0 + 0.5).astype(np.uint8)


BACKENDS = {"rvm": RVM, "birefnet": BiRefNet, "mediapipe": MediaPipeSelfie}


# ---------------------------------------------------------------- 영상 입출력


def read_frames(path: Path, start: float = 0.0, duration: float | None = None) -> tuple[Iterator[np.ndarray], dict]:
    info = ff.probe(path)
    w, h = info["width"], info["height"]
    cmd = ["ffmpeg", "-v", "error"]
    if start:
        cmd += ["-ss", f"{start:.3f}"]
    if duration:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE)

    def gen() -> Iterator[np.ndarray]:
        size = w * h * 3
        try:
            while True:
                buf = proc.stdout.read(size)
                if len(buf) < size:
                    break
                yield np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 3)
        finally:
            proc.stdout.close()
            proc.wait()

    return gen(), info


def matte_video(src: Path, out: Path, cfg, models_dir: Path, start: float = 0.0, duration: float | None = None) -> dict:
    """src 의 알파 마스크 영상을 out(회색조 H.264)으로 쓴다. 프레임 수·시각은 src 와 같다."""
    import time

    frames, info = read_frames(src, start, duration)
    w, h = info["width"], info["height"]
    backend = BACKENDS[cfg.model](cfg, models_dir, h)
    span = max(0.05, cfg.ceil - cfg.floor)
    lut = (np.clip((np.arange(256) / 255.0 - cfg.floor) / span, 0, 1) * 255 + 0.5).astype(np.uint8)
    out = ff.safe_output(out)
    tmp = out.with_name(f".{out.stem}.part{out.suffix}")
    enc = subprocess.Popen(
        [
            "ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "gray", "-s", f"{w}x{h}",
            "-r", f"{info['fps']:.6f}", "-i", "-",
            # 전체 범위(0~255)로 저장해야 완전 투명·완전 불투명이 보존된다.
            "-vf", "scale=out_range=full", "-color_range", "pc", "-pix_fmt", "yuvj420p",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "14", str(tmp),
        ],
        stdin=subprocess.PIPE,
    )
    n, flicker, coverage, prev, t0 = 0, 0.0, 0.0, None, time.time()
    cx, top, left, right = [], [], [], []
    try:
        for frame in frames:
            a = lut[backend(frame)]
            enc.stdin.write(a.tobytes())
            small = a[::4, ::4].astype(np.int16)
            if prev is not None:
                flicker += float(np.abs(small - prev).mean())
            prev = small
            mask = small > 127
            c = float(mask.mean())
            coverage += c
            if c > 0.02:
                cols, rows = np.flatnonzero(mask.any(axis=0)), np.flatnonzero(mask.any(axis=1))
                cx.append(float((mask.sum(axis=0) * np.arange(mask.shape[1])).sum() / mask.sum() / mask.shape[1]))
                top.append(rows[0] / mask.shape[0])
                left.append(cols[0] / mask.shape[1])
                right.append((cols[-1] + 1) / mask.shape[1])
            n += 1
        enc.stdin.close()
        if enc.wait() != 0 or n == 0:
            raise RuntimeError("알파 영상 인코딩 실패")
        tmp.replace(out)
    finally:
        tmp.unlink(missing_ok=True)
    sec = time.time() - t0
    return {
        "model": cfg.model if cfg.model != "rvm" else f"rvm_{cfg.rvm_variant}",
        "frames": n,
        "seconds": round(sec, 1),
        "fps": round(n / sec, 2),
        "flicker": round(flicker / max(1, n - 1), 3),  # 연속 프레임 간 알파 변화량(낮을수록 안정)
        "coverage": round(coverage / n, 3),  # 인물이 차지하는 화면 비율
        # 인물 위치(프레임 대비 0~1). 레이아웃이 인물을 화면 어디에 놓을지 정할 때 쓴다.
        "person": {
            "cx": round(float(np.median(cx)), 3) if cx else 0.5,
            "top": round(float(np.percentile(top, 5)), 3) if top else 0.0,
            "left": round(float(np.percentile(left, 5)), 3) if left else 0.0,
            "right": round(float(np.percentile(right, 95)), 3) if right else 1.0,
        },
    }


def matte(proj: Project) -> dict:
    """[5b] 편집본 전체의 알파를 만든다(레이아웃이 켜져 있을 때만)."""
    cfg = proj.cfg.matte
    if not proj.cfg.layout.enabled:
        proj.mark("matte")
        return {}
    stats = matte_video(proj.p("edited.mp4"), proj.p("alpha.mp4"), cfg, proj.cfg.path("models_dir"))
    if stats["coverage"] < 0.03:
        log.warning("인물이 거의 검출되지 않았습니다(화면의 %.1f%%). 조명·구도를 확인하세요.", stats["coverage"] * 100)
    proj.write("matte.json", stats)
    proj.mark("matte")
    return stats
