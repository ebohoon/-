"""합성 영상으로 전체 파이프라인을 실제 FFmpeg 로 돌린다(ASR 만 가짜 대본으로 대체)."""

import hashlib
import os
import shutil
import subprocess
import time

import pytest

from autoedit import detect, ffmpeg as ff, ingest, pipeline
from autoedit.config import PlatformCfg
from autoedit.project import Project
from autoedit.review.server import build_state, save_cuts, save_final
from autoedit.transcribe import extract_audio

pytestmark = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg 필요")

# 0~2 무음, 2~10 말, 10~13 무음, 13~40 말
SPEECH = "between(t,2,10)+between(t,13,40)"


def md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


@pytest.fixture
def project(cfg):
    return make_project_src(cfg)


def make_project(cfg):
    return make_project_src(cfg)[0]


def make_project_src(cfg):
    cfg.shorts.min_duration, cfg.shorts.max_duration, cfg.shorts.target_duration = 8, 20, 12
    cfg.render.preview_height = 180
    cfg.render.platforms = {
        "youtube": PlatformCfg(kind="longform", width=640, height=360, preset="ultrafast"),
        "youtube_shorts": PlatformCfg(kind="short", width=180, height=320, preset="ultrafast", safe_bottom=0.18),
    }
    cfg.edit.preset = "ultrafast"
    pipeline.setup(cfg)
    src = cfg.input_dir / "sample talk.mp4"
    subprocess.run(
        ["ffmpeg", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "testsrc=s=640x360:r=25:d=40",
         "-f", "lavfi", "-i", f"sine=f=220:d=40,volume='0.25*({SPEECH})':eval=frame",
         "-c:v", "libx264", "-preset", "ultrafast", "-c:a", "aac", str(src)],
        check=True,
    )
    os.utime(src, (time.time() - 60,) * 2)
    proj = ingest.ingest(cfg, src)
    extract_audio(proj)
    words, t = [], 2.0
    sentences = [
        "왜 전략이 중요할까요?", "음", "전략은 방향을 정합니다.",
        "많은 학생이 계획 없이 문제집만 풉니다.", "그러면 약점이 어디인지 모릅니다.",
        "데이터를 기록하면 흐름이 보입니다.", "오답 유형을 세 가지로 나눠 보세요.",
        "개념 부족과 계산 실수는 처방이 다릅니다.", "전략은 그 차이에서 출발합니다.",
        "복습 주기도 데이터로 정할 수 있습니다.", "결국 방향이 속도를 이깁니다.",
    ]
    for s in sentences:
        for tok in s.split():
            if 9.4 < t < 13:  # 10~13초는 실제로 무음이므로 단어를 두지 않는다
                t = 13.0
            words.append({"i": len(words), "text": tok, "start": round(t, 2), "end": round(t + 0.5, 2), "prob": 0.9})
            t += 0.6
        t += 0.3
    proj.write("transcript.json", {"language": "ko", "words": words, "segments": []})
    proj.mark("transcribe")
    detect.detect(proj)
    return proj, src


def test_full_pipeline(project, cfg):
    proj, src = project
    before = md5(src)
    assert ingest.scan(cfg) == [src] and ingest.pending(cfg) == []

    cands = proj.read("candidates.json")
    kinds = {c["type"] for c in cands}
    assert {"silence", "filler"} <= kinds
    silences = [c for c in cands if c["type"] == "silence"]
    assert any(abs(c["start"] - 0) < 0.1 and 1.5 < c["end"] <= 2.0 for c in silences)
    assert any(10 < c["start"] < 10.5 and 12.5 < c["end"] < 13 for c in silences)

    # 게이트 1: 승인 전에는 편집되지 않는다
    with pytest.raises(pipeline.GateError):
        pipeline.build(proj)
    assert not proj.p("edited.mp4").exists()

    filler = next(c for c in cands if c["type"] == "filler")
    res = save_cuts(proj, {"decisions": {filler["id"]: "keep", "bogus": "cut"}, "manual": [{"start": 38.0, "end": 40.0}], "approved": True})
    assert res["next"] == "edit" and "bogus" not in proj.read("review.json")["decisions"]

    pipeline.build(proj)
    edl = proj.read("edl.json")
    info = ff.probe(proj.p("edited.mp4"))
    assert abs(info["duration"] - edl["duration"]) < 0.1
    assert 30 < edl["duration"] < 35  # 40초에서 무음 ~4.6초 + 수동 2초 삭제
    assert abs(edl["loudness"]["output_lufs"] - cfg.audio.target_lufs) < 1.5
    edited = proj.read("transcript_edited.json")["words"]
    assert any(w["text"] == "음" for w in edited)  # 유지로 바꾼 추임새는 남는다
    assert edited[0]["start"] < 0.5  # 앞 무음이 사라져 말이 바로 시작
    assert proj.p("captions.srt").read_text(encoding="utf-8").startswith("1\n00:00:0")
    shorts = proj.read("shorts.json")
    assert shorts and all(8 <= s["end"] - s["start"] <= 20.5 for s in shorts)
    assert proj.read("metadata.json")["hashtags"][0].startswith("#")
    state = build_state(proj)
    assert state["project"]["next"] == "final_review" and len(state["previews"]) == 1 + len(shorts)
    for p in state["previews"]:
        assert (proj.p("previews") / p["file"]).stat().st_size > 1000

    # 자막 교정: 텍스트만 바뀌고 미리보기만 다시 만들면 된다
    from autoedit.review.server import save_captions

    cue = next(c for c in state["captions"] if "전략은" in c["text"])
    res = save_captions(proj, {"cues": [{"src": cue["src"], "text": cue["text"].replace("전략은", "좋은 전략은")}]})
    assert res == {"ok": True, "changed": 1, "next": "preview"}
    assert "좋은 전략은" in proj.p("captions.srt").read_text(encoding="utf-8")
    assert abs(ff.probe(proj.p("edited.mp4"))["duration"] - edl["duration"]) < 0.1  # 영상은 그대로
    assert proj.read("shorts.json") == shorts  # 숏폼 선택도 그대로
    pipeline.build(proj)
    assert save_captions(proj, {"cues": [{"src": [999999], "text": "x"}]})["changed"] == 0

    # 게이트 2: 승인 전에는 최종 렌더링되지 않는다
    with pytest.raises(pipeline.GateError):
        pipeline.final_render(proj)
    assert not cfg.output_dir.joinpath(proj.id).exists()

    drop = shorts[-1]["id"]
    save_final(proj, {"approved": True, "shorts": [{"id": s["id"], "selected": s["id"] != drop, "title": "전략의 원칙"} for s in shorts], "metadata": {"title": "전략이 전부다", "hashtags": ["#전략"]}})
    results = pipeline.final_render(proj)
    assert {r["platform"] for r in results} == {"youtube", "youtube_shorts"} or len(shorts) == 1
    assert drop not in {r["id"] for r in results} or len(shorts) == 1
    long = next(r for r in results if r["id"] == "longform")
    assert (long["width"], long["height"]) == (640, 360)
    out = ff.probe(long["file"])
    assert out["has_audio"] and abs(out["duration"] - edl["duration"]) < 0.2
    for r in results:
        if r["platform"] == "youtube_shorts":
            assert (r["width"], r["height"]) == (180, 320)
    txt = (cfg.output_dir / proj.id / "youtube" / f"{proj.id}.txt").read_text(encoding="utf-8")
    assert txt.startswith("전략이 전부다") and "#전략" in txt
    assert Project.load(cfg, proj.id).next_stage() is None

    # 원본은 그대로이고 입력 폴더에는 아무것도 생기지 않았다
    assert md5(src) == before
    assert [p.name for p in cfg.input_dir.iterdir()] == [src.name]

    # 컷을 다시 저장하면 이후 단계가 모두 무효가 된다
    save_cuts(proj, {"approved": False})
    assert Project.load(cfg, proj.id).next_stage() == "cut_review"


def test_source_and_input_dir_are_write_protected(project, cfg):
    _, src = project
    for target in (src, cfg.input_dir / "new.mp4", cfg.input_dir / "sub" / "x.json"):
        with pytest.raises(ff.UnsafeOutputError):
            ff.safe_output(target)
    assert ff.safe_output(cfg.workspace_dir / "ok.json").parent.exists()
