"""프로젝트(영상 1개) 단위 작업 폴더와 단계 상태 관리."""

from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from . import ffmpeg as ff
from .config import Config

# 순서가 곧 의존 관계다. 앞 단계를 다시 돌리면 뒤 단계는 모두 무효가 된다.
STAGES = [
    "ingest",
    "transcribe",
    "detect",
    "cut_review",  # 검수 게이트 1
    "edit",
    "matte",
    "captions",
    "shorts",
    "metadata",
    "scenes",
    "preview",
    "final_review",  # 검수 게이트 2
    "render",
]


def slugify(name: str) -> str:
    s = re.sub(r"[^\w가-힣\-]+", "_", name, flags=re.UNICODE).strip("_")
    return s or "video"


def read_json(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: Any) -> None:
    path = ff.safe_output(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


class Project:
    def __init__(self, cfg: Config, project_id: str):
        self.cfg = cfg
        self.id = project_id
        self.dir = cfg.workspace_dir / project_id
        self.state: dict = read_json(self.dir / "project.json", {}) or {}

    # ------------------------------------------------------------ 생성/조회
    @classmethod
    def create(cls, cfg: Config, source: Path) -> "Project":
        source = source.resolve()
        pid = slugify(source.stem)
        proj = cls(cfg, pid)
        st = source.stat()
        fingerprint = {"size": st.st_size, "mtime": int(st.st_mtime)}
        if proj.state:
            if proj.state.get("source") != str(source):
                raise ValueError(
                    f"같은 이름의 프로젝트가 이미 있습니다: {pid} ({proj.state.get('source')})"
                )
            if proj.state.get("fingerprint") != fingerprint:
                # 원본이 바뀌었으면 기존 분석 결과는 믿을 수 없다.
                proj.state["fingerprint"] = fingerprint
                proj.state["stages"] = {}
                proj.save()
            return proj
        proj.state = {
            "id": pid,
            "source": str(source),
            "fingerprint": fingerprint,
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "stages": {},
        }
        proj.save()
        return proj

    @classmethod
    def load(cls, cfg: Config, project_id: str) -> "Project":
        proj = cls(cfg, project_id)
        if not proj.state:
            # 파일명/경로로도 찾을 수 있게 한다.
            alt = cls(cfg, slugify(Path(project_id).stem))
            if alt.state:
                return alt
            raise FileNotFoundError(f"프로젝트가 없습니다: {project_id} (먼저 analyze 실행)")
        return proj

    @classmethod
    def all(cls, cfg: Config) -> list["Project"]:
        if not cfg.workspace_dir.exists():
            return []
        out = []
        for d in sorted(cfg.workspace_dir.iterdir()):
            if (d / "project.json").exists():
                out.append(cls(cfg, d.name))
        return out

    # ------------------------------------------------------------ 상태
    @property
    def source(self) -> Path:
        return Path(self.state["source"])

    @property
    def info(self) -> dict:
        return self.state.get("probe", {})

    def save(self) -> None:
        write_json(self.dir / "project.json", self.state)

    def done(self, stage: str) -> bool:
        return bool(self.state.get("stages", {}).get(stage))

    def mark(self, stage: str) -> None:
        """단계 완료 기록. 뒤 단계는 무효화한다(검수 승인 포함)."""
        stages = self.state.setdefault("stages", {})
        stages[stage] = time.strftime("%Y-%m-%d %H:%M:%S")
        for later in STAGES[STAGES.index(stage) + 1 :]:
            stages.pop(later, None)
        self.save()

    def unmark(self, stage: str) -> None:
        stages = self.state.setdefault("stages", {})
        for s in STAGES[STAGES.index(stage) :]:
            stages.pop(s, None)
        self.save()

    def next_stage(self) -> str | None:
        for s in STAGES:
            if not self.done(s):
                return s
        return None

    # ------------------------------------------------------------ 파일
    def p(self, name: str) -> Path:
        return self.dir / name

    def read(self, name: str, default: Any = None) -> Any:
        return read_json(self.p(name), default)

    def write(self, name: str, data: Any) -> None:
        write_json(self.p(name), data)

    @property
    def output_dir(self) -> Path:
        return self.cfg.output_dir / self.id
