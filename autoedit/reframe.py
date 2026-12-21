"""[8] 얼굴 추적 기반 리프레이밍. MediaPipe 로 얼굴 위치를 찾고, 차분한 카메라 워크가 되도록 경로를 다듬는다.

MediaPipe/OpenCV 가 없거나 얼굴을 못 찾으면 중앙 크롭으로 대체한다.
"""

from __future__ import annotations

import json
import logging
import urllib.request
from pathlib import Path

import numpy as np

from . import ffmpeg as ff

log = logging.getLogger("autoedit.reframe")
MODEL_URL = "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"


def crop_size(src_w: int, src_h: int, out_w: int, out_h: int) -> tuple[int, int]:
    """원본 안에 들어가는 가장 큰 목표 비율 사각형."""
    target = out_w / out_h
    if src_w / src_h > target:
        return ff.even(src_h * target), ff.even(src_h) if src_h % 2 == 0 else src_h - 1
    return (src_w if src_w % 2 == 0 else src_w - 1), ff.even(src_w / target)


def _model_path(models_dir: Path) -> Path:
    path = models_dir / "blaze_face_short_range.tflite"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(MODEL_URL, tmp)
        tmp.replace(path)
    return path


def _detect(detector, mp, cv2, frame) -> list[tuple[float, float, float]]:
    """프레임에서 얼굴 (cx, cy, 면적) 을 정규화 좌표로 돌려준다.

    BlazeFace 근거리 모델은 화면 대비 작은 얼굴을 놓친다. 전체 프레임에서 못 찾으면
    정사각형 타일로 나눠 다시 찾는다(멀리 앉은 화자, 와이드 구도 대응).
    """
    h, w = frame.shape[:2]
    side = min(w, h)
    regions = [(0, 0, w, h)]
    if w != h:
        n = 3 if max(w, h) / side > 1.3 else 2
        for k in range(n):
            off = round((max(w, h) - side) * k / (n - 1))
            regions.append((off, 0, side, side) if w > h else (0, off, side, side))
    for x0, y0, rw, rh in regions:
        crop = frame[y0 : y0 + rh, x0 : x0 + rw]
        scale = 640 / max(rw, rh)
        if scale < 1:  # 검출 모델 입력이 작으므로 줄여서 넘겨도 손실이 없다
            crop = cv2.resize(crop, (int(rw * scale), int(rh * scale)))
        else:
            scale = 1.0
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        result = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        faces = []
        for d in result.detections:
            b = d.bounding_box
            fw, fh = b.width / scale, b.height / scale
            faces.append(((x0 + b.origin_x / scale + fw / 2) / w, (y0 + b.origin_y / scale + fh / 2) / h, fw * fh))
        if faces:
            return faces
    return []


def track_faces(video: Path, start: float, end: float, cfg, models_dir: Path) -> list[tuple[float, float, float]]:
    """(t, cx, cy) 목록. t 는 구간 시작 기준, cx·cy 는 0~1 정규화 좌표."""
    try:
        import cv2
        import mediapipe as mp
        from mediapipe.tasks import python as mpp
        from mediapipe.tasks.python import vision
    except (ImportError, OSError) as e:
        log.warning("MediaPipe 를 쓸 수 없어 중앙 크롭으로 대체합니다 (%s)", e)
        return []
    try:
        detector = vision.FaceDetector.create_from_options(
            vision.FaceDetectorOptions(
                base_options=mpp.BaseOptions(model_asset_path=str(_model_path(models_dir))),
                min_detection_confidence=cfg.min_confidence,
            )
        )
    except Exception as e:  # 모델 다운로드 실패, GL 라이브러리 누락 등
        log.warning("얼굴 검출기를 만들 수 없어 중앙 크롭으로 대체합니다 (%s)", e)
        return []

    cap = cv2.VideoCapture(str(video))
    points: list[tuple[float, float, float]] = []
    prev: tuple[float, float] | None = None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, start * 1000)
        step = 1.0 / cfg.sample_fps
        next_t = start
        while True:
            ok, frame = cap.read()
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or t > end + step:
                break
            if t < next_t:
                continue
            next_t += step
            faces = _detect(detector, mp, cv2, frame)
            if not faces:
                continue
            if prev is None:
                cx, cy, _ = max(faces, key=lambda f: f[2])  # 가장 큰 얼굴 = 화자
            else:
                # 여러 명이면 직전 위치에 가까운 얼굴을 따라간다(화자가 튀지 않게).
                cx, cy, _ = min(faces, key=lambda f: (f[0] - prev[0]) ** 2 + (f[1] - prev[1]) ** 2)
            prev = (cx, cy)
            points.append((round(t - start, 3), float(cx), float(cy)))
    finally:
        cap.release()
        detector.close()
    return points


def smooth_path(points: list[tuple[float, float, float]], duration: float, fps: float, cfg) -> np.ndarray:
    """프레임별 (cx, cy). 이동 평균 → 데드존 → 속도 제한 순으로 흔들림을 없앤다."""
    n = max(1, int(round(duration * fps)))
    t = np.arange(n) / fps
    if not points:
        return np.tile([0.5, cfg.face_y_anchor], (n, 1))
    pt = np.array(points)
    raw = np.stack([np.interp(t, pt[:, 0], pt[:, 1]), np.interp(t, pt[:, 0], pt[:, 2])], axis=1)

    win = max(1, int(cfg.smoothing_sec * fps)) | 1
    pad = win // 2
    kernel = np.ones(win) / win
    sm = np.stack(
        [np.convolve(np.pad(raw[:, k], pad, mode="edge"), kernel, mode="valid") for k in range(2)], axis=1
    )

    out = np.empty_like(sm)
    cur = sm[0].copy()
    max_step = cfg.max_speed / fps
    for i in range(n):
        delta = sm[i] - cur
        for k in range(2):
            # 얼굴이 데드존을 벗어난 만큼만 따라간다. 작은 움직임에는 화면이 고정된다.
            if abs(delta[k]) > cfg.deadzone:
                move = delta[k] - np.sign(delta[k]) * cfg.deadzone
                cur[k] += float(np.clip(move, -max_step, max_step))
        out[i] = cur
    return out


def crop_commands(path: np.ndarray, fps: float, src_w: int, src_h: int, cw: int, ch: int, y_anchor: float) -> tuple[str, int, int]:
    """sendcmd 스크립트와 첫 프레임 크롭 좌표."""
    xs = np.clip(path[:, 0] * src_w - cw / 2, 0, src_w - cw)
    # 세로 크롭에서는 얼굴이 화면 중앙보다 약간 위에 오도록 한다.
    ys = np.clip(path[:, 1] * src_h - ch * y_anchor, 0, src_h - ch)
    xs, ys = np.round(xs).astype(int), np.round(ys).astype(int)
    lines, last = [], None
    for i, (x, y) in enumerate(zip(xs, ys)):
        if (x, y) != last:
            lines.append(f"{i / fps:.4f} crop x {x}, crop y {y};")
            last = (x, y)
    return "\n".join(lines) + "\n", int(xs[0]), int(ys[0])


def reframe_filter(
    video: Path, start: float, end: float, src_w: int, src_h: int, fps: float,
    out_w: int, out_h: int, cfg, models_dir: Path, cmd_path: Path,
) -> tuple[str, dict]:
    """구간을 목표 비율로 자르는 ffmpeg 필터 문자열과 추적 통계."""
    cw, ch = crop_size(src_w, src_h, out_w, out_h)
    if (cw, ch) == (src_w - src_w % 2, src_h - src_h % 2):
        return f"scale={out_w}:{out_h}", {"faces": 0, "mode": "none"}
    # 같은 구간을 플랫폼마다 다시 추적하지 않도록 결과를 보관한다.
    cache = cmd_path.parent.parent / "facetrack" / f"{start:.3f}_{end:.3f}.json"
    if cache.exists():
        points = [tuple(p) for p in json.loads(cache.read_text())]
    else:
        points = track_faces(video, start, end, cfg, models_dir)
        ff.safe_output(cache).write_text(json.dumps(points))
    path = smooth_path(points, end - start, fps, cfg)
    script, x0, y0 = crop_commands(path, fps, src_w, src_h, cw, ch, cfg.face_y_anchor if ch < src_h - 1 else 0.5)
    ff.safe_output(cmd_path).write_text(script, encoding="utf-8")
    esc = str(cmd_path).replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    vf = f"sendcmd=f='{esc}',crop={cw}:{ch}:{x0}:{y0},scale={out_w}:{out_h}:flags=lanczos"
    stats = {"faces": len(points), "samples": int((end - start) * cfg.sample_fps), "mode": "face" if points else "center"}
    return vf, stats
