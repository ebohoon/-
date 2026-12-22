"""명령줄 인터페이스."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from . import ingest, pipeline
from .config import load_config
from .ffmpeg import FFmpegError, UnsafeOutputError
from .project import Project


def _resolve_sources(cfg, target: str | None, all_: bool) -> list[Path]:
    if all_ or not target:
        return ingest.pending(cfg)
    p = Path(target)
    if p.exists():
        return [p]
    in_input = cfg.input_dir / target
    if in_input.exists():
        return [in_input]
    return [Project.load(cfg, target).source]


def cmd_scan(cfg, args):
    files, pend = ingest.scan(cfg), set(ingest.pending(cfg))
    if not files:
        print(f"영상이 없습니다. {cfg.input_dir} 에 원본을 넣으세요.")
    for f in files:
        print(f"{'신규' if f in pend else '분석됨'}  {f.relative_to(cfg.input_dir)}")


def cmd_analyze(cfg, args):
    sources = _resolve_sources(cfg, args.target, args.all)
    if not sources:
        print("분석할 새 영상이 없습니다.")
    for src in sources:
        proj = pipeline.analyze(cfg, src, force=args.force, redetect=args.redetect)
        cands = proj.read("candidates.json", [])
        cut = sum(c["end"] - c["start"] for c in cands if c["default"] == "cut")
        print(f"[{proj.id}] 삭제 후보 {len(cands)}건 (기본 삭제 {cut:.1f}초) → autoedit review {proj.id}")


def cmd_review(cfg, args):
    from .review.server import serve

    pipeline.setup(cfg)
    serve(Project.load(cfg, args.project), port=args.port, open_browser=not args.no_browser)


def cmd_approve(cfg, args):
    proj = Project.load(cfg, args.project)
    pipeline.approve(proj, args.gate)
    print(pipeline.status_line(proj))


def cmd_build(cfg, args):
    proj = Project.load(cfg, args.project)
    pipeline.build(proj, args.from_stage)
    edl = proj.read("edl.json")
    print(f"[{proj.id}] {edl['source_duration']:.1f}초 → {edl['duration']:.1f}초 ({edl['removed']:.1f}초 삭제)")
    print(pipeline.status_line(proj))


def cmd_render(cfg, args):
    proj = Project.load(cfg, args.project)
    for r in pipeline.final_render(proj, args.platform or None):
        print(f"{r['platform']:<18} {r['id']:<9} {r['width']}x{r['height']} {r['duration']:>6.1f}s  {r['file']}")


def cmd_status(cfg, args):
    projects = Project.all(cfg)
    if not projects:
        print("프로젝트가 없습니다.")
    for p in projects:
        print(pipeline.status_line(p))


def cmd_watch(cfg, args):
    print(f"{cfg.input_dir} 감시 중… (Ctrl+C 로 종료)")
    try:
        while True:
            for src in ingest.pending(cfg):
                try:
                    proj = pipeline.analyze(cfg, src)
                    print(f"[{proj.id}] 분석 완료 → autoedit review {proj.id}")
                except Exception as e:  # 한 파일의 실패가 감시를 멈추지 않게 한다
                    logging.getLogger("autoedit").error("%s 분석 실패: %s", src.name, e)
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="autoedit", description="AI 영상 편집 자동화")
    ap.add_argument("--config", help="설정 파일 (기본: config/config.yaml)")
    ap.add_argument("--root", default=".", help="프로젝트 루트")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("scan", help="입력 폴더의 영상 목록").set_defaults(fn=cmd_scan)

    p = sub.add_parser("analyze", help="음성 인식 + 삭제 후보 탐지")
    p.add_argument("target", nargs="?", help="영상 파일/프로젝트 (생략 시 신규 전체)")
    p.add_argument("--all", action="store_true")
    p.add_argument("--force", action="store_true", help="음성 인식부터 다시")
    p.add_argument("--redetect", action="store_true", help="음성 인식은 그대로 두고 후보 탐지만 다시 (탐지 설정을 바꿨을 때)")
    p.set_defaults(fn=cmd_analyze)

    p = sub.add_parser("review", help="검수 화면 열기 (컷 검수 / 최종 검수)")
    p.add_argument("project")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    p.set_defaults(fn=cmd_review)

    p = sub.add_parser("approve", help="화면 없이 승인")
    p.add_argument("project")
    p.add_argument("gate", choices=["cuts", "final"])
    p.set_defaults(fn=cmd_approve)

    p = sub.add_parser("build", help="컷 편집 → 자막 → 숏폼 → 메타데이터 → 미리보기")
    p.add_argument("project")
    p.add_argument("--from", dest="from_stage", help="이 단계부터 다시 (edit|captions|shorts|metadata|preview)")
    p.set_defaults(fn=cmd_build)

    p = sub.add_parser("render", help="플랫폼별 최종 렌더링")
    p.add_argument("project")
    p.add_argument("--platform", action="append", help="특정 플랫폼만 (여러 번 지정 가능)")
    p.set_defaults(fn=cmd_render)

    sub.add_parser("status", help="프로젝트별 진행 상태").set_defaults(fn=cmd_status)

    p = sub.add_parser("watch", help="입력 폴더를 감시하며 새 영상 자동 분석")
    p.add_argument("--interval", type=float, default=10)
    p.set_defaults(fn=cmd_watch)

    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    try:
        cfg = load_config(args.config, args.root)
        args.fn(cfg, args)
    except (pipeline.GateError, UnsafeOutputError, FileNotFoundError, ValueError, FFmpegError, RuntimeError) as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
