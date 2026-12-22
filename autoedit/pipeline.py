"""단계 오케스트레이션. 두 개의 검수 게이트를 통과해야만 다음으로 넘어간다.

analyze ──▶ [게이트1: 컷 검수] ──▶ build ──▶ [게이트2: 최종 검수] ──▶ render
"""

from __future__ import annotations

import logging
from pathlib import Path

from . import ffmpeg as ff
from . import captions, compose, detect, edit, ingest, matte, metadata, render, shorts, transcribe
from .config import Config
from .project import STAGES, Project

log = logging.getLogger("autoedit")


class GateError(RuntimeError):
    """검수 승인이 없어 진행할 수 없음."""


BUILD_STEPS = [
    ("edit", edit.edit, "컷 편집·음량 정규화"),
    ("matte", matte.matte, "인물 배경 제거"),
    ("captions", captions.captions, "자막·키워드"),
    ("shorts", shorts.shorts, "숏폼 후보 추출"),
    ("metadata", metadata.metadata, "제목·설명·해시태그"),
    ("scenes", compose.scenes, "장면·장표 구성"),
    ("preview", render.preview, "미리보기 렌더링"),
]


def setup(cfg: Config) -> None:
    """원본 보호 등록. 어떤 명령이든 가장 먼저 호출한다."""
    ff.protect(directory=cfg.input_dir)
    for d in (cfg.input_dir, cfg.workspace_dir, cfg.output_dir):
        d.mkdir(parents=True, exist_ok=True)


def analyze(cfg: Config, source: Path, force: bool = False, redetect: bool = False) -> Project:
    setup(cfg)
    proj = ingest.ingest(cfg, source)
    if force:
        proj.unmark("transcribe")
    elif redetect:
        proj.unmark("detect")
    if not proj.done("transcribe"):
        log.info("[%s] 음성 인식 중 (%s)…", proj.id, cfg.transcribe.model)
        transcribe.transcribe(proj)
    if not proj.done("detect"):
        log.info("[%s] 삭제 후보 탐지 중…", proj.id)
        detect.detect(proj)
    return proj


def approve(proj: Project, gate: str) -> None:
    """화면 없이 승인(자동화·테스트용). gate: cuts | final"""
    if gate == "cuts":
        if not proj.done("detect"):
            raise GateError("아직 분석되지 않았습니다.")
        review = proj.read("review.json", {}) or {}
        review["approved"] = True
        proj.write("review.json", review)
        proj.mark("cut_review")
    elif gate == "final":
        if not proj.done("preview"):
            raise GateError("미리보기가 없습니다. 먼저 build 를 실행하세요.")
        proj.mark("final_review")
    else:
        raise ValueError(gate)


def build(proj: Project, from_stage: str | None = None) -> None:
    setup(proj.cfg)
    if not proj.done("cut_review"):
        raise GateError(f"컷 검수가 승인되지 않았습니다: autoedit review {proj.id}")
    if from_stage:
        if from_stage not in [s for s, _, _ in BUILD_STEPS]:
            raise ValueError(f"--from 은 {[s for s, _, _ in BUILD_STEPS]} 중 하나여야 합니다")
        proj.unmark(from_stage)
    for stage, fn, label in BUILD_STEPS:
        if proj.done(stage):
            continue
        log.info("[%s] %s…", proj.id, label)
        fn(proj)


def final_render(proj: Project, only: list[str] | None = None) -> list[dict]:
    setup(proj.cfg)
    if not proj.done("final_review"):
        raise GateError(f"최종 검수가 승인되지 않았습니다: autoedit review {proj.id}")
    return render.render(proj, only)


def status_line(proj: Project) -> str:
    nxt = proj.next_stage()
    hint = {
        None: "완료",
        "cut_review": f"컷 검수 대기 → autoedit review {proj.id}",
        "final_review": f"최종 검수 대기 → autoedit review {proj.id}",
        "render": f"렌더링 가능 → autoedit render {proj.id}",
    }.get(nxt)
    if hint is None:
        hint = (
            f"분석 필요 → autoedit analyze {proj.id}"
            if STAGES.index(nxt) < STAGES.index("cut_review")
            else f"빌드 필요 → autoedit build {proj.id}"
        )
    return f"{proj.id:<32} {hint}"
