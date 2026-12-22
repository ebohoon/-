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


def cmd_cards(cfg, args) -> int:
    from . import compose

    pipeline.setup(cfg)
    for f in compose.cards(Project.load(cfg, args.project)):
        print(f)
    return 0


def cmd_slides(cfg, args) -> int:
    from . import compose

    pipeline.setup(cfg)
    proj = Project.load(cfg, args.project)
    if not proj.p("slides.md").exists():
        print("slides.md 가 없습니다. layout.enabled: true 로 build 를 먼저 실행하세요.")
        return 1
    draft = compose.draft_slides(proj)
    if not draft:
        print("초안을 만들지 못했습니다. config.yaml 의 llm.provider 와 ANTHROPIC_API_KEY 를 확인하세요.")
        return 1
    with proj.p("slides.md").open("a", encoding="utf-8") as f:
        f.write("\n<!-- 아래는 자동 초안입니다. 고치거나 지운 뒤 build --from scenes -->\n" + draft)
    print(f"초안을 추가했습니다: {proj.p('slides.md')}\n확인·수정 후: autoedit build {proj.id} --from scenes")
    return 0


def cmd_thumbnail(cfg, args) -> int:
    from . import compose

    pipeline.setup(cfg)
    print(compose.thumbnail(Project.load(cfg, args.project), args.text, args.time))
    return 0


def cmd_doctor(cfg, args) -> int:
    from . import doctor

    info = doctor.system_info()
    print(f"OS        {info['os']}")
    print(f"CPU       {info['cpu']} ({info['cores']} 스레드)")
    print(f"RAM       {info['ram_gb']} GB")
    for g in info["gpus"] or [{"name": "없음(또는 확인 불가)", "vram_gb": None}]:
        print(f"GPU       {g['name']}" + (f" · VRAM {g['vram_gb']} GB" if g.get("vram_gb") else ""))
    print(f"FFmpeg    {'있음' if info['ffmpeg'] else '없음 — 설치 필요'} · FFmpeg 에 포함된 하드웨어 인코더(GPU 가 있어야 동작): {', '.join(info['hw_encoders']) or '없음'}")
    print(f"ONNX      {', '.join(info['onnx_providers']) or '미설치'}")
    print("\n권장 설정")
    for line in doctor.recommend(info):
        print(f"  - {line}")
    return 0


def cmd_matte_test(cfg, args) -> int:
    from . import doctor

    pipeline.setup(cfg)
    results = doctor.matte_test(cfg, Path(args.video), args.start, args.seconds, [m.strip() for m in args.models.split(",") if m.strip()])
    print(f"{'모델':<18}{'처리속도':>10}{'실시간배수':>10}{'떨림':>8}")
    for r in results:
        if "error" in r:
            print(f"{r['model']:<18} 실패: {r['error']}")
        else:
            print(f"{r['model']:<18}{r['fps']:>8.1f}fps{r['realtime']:>9.2f}x{r['flicker']:>8.2f}")
    print(f"\n합성 결과 영상: {cfg.workspace_dir / '_matte_test' / Path(args.video).stem}")
    return 0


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

    p = sub.add_parser("cards", help="인스타그램 카드뉴스(장표를 1080×1350 이미지로)")
    p.add_argument("project")
    p.set_defaults(fn=cmd_cards)

    p = sub.add_parser("slides", help="LLM 으로 slides.md 초안 추가(llm.provider 필요)")
    p.add_argument("project")
    p.set_defaults(fn=cmd_slides)

    p = sub.add_parser("thumbnail", help="썸네일 생성(레이아웃 사용 프로젝트)")
    p.add_argument("project")
    p.add_argument("--text", help="문구. **굵게** 는 강조색. 생략하면 영상 제목")
    p.add_argument("--time", type=float, help="인물 프레임을 가져올 편집본 시각(초)")
    p.set_defaults(fn=cmd_thumbnail)

    sub.add_parser("doctor", help="PC 사양 점검과 권장 설정").set_defaults(fn=cmd_doctor)

    p = sub.add_parser("matte-test", help="배경 제거 모델 비교(같은 구간을 여러 모델로 처리)")
    p.add_argument("video")
    p.add_argument("--start", type=float, default=0.0)
    p.add_argument("--seconds", type=float, default=8.0)
    p.add_argument("--models", default="rvm_mobilenetv3,rvm_resnet50,mediapipe", help="쉼표로 구분. birefnet 은 GPU 가 없으면 매우 느리다")
    p.set_defaults(fn=cmd_matte_test)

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
