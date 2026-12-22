"""레이아웃 A/B: 장표 문법, 인물 이동 곡선, 그리고 실제 FFmpeg 합성."""

import shutil

import numpy as np
import pytest

from autoedit import compose, ffmpeg as ff, matte, pipeline
from autoedit.compose import _ramp, parse_slides

from .conftest import words

WS = words(("직무는", 1.0, 1.5), ("과업의", 1.6, 2.1), ("묶음이다.", 2.2, 2.9), ("자동화는", 20.0, 20.6), ("과업", 20.7, 21.0), ("단위로", 21.1, 21.6), ("일어난다.", 21.7, 22.4))

MD = """<!-- 안내문 안의
## 00:01 | 이것은 예시라서 무시된다
-->
## 00:05 | 첫 장표
- 항목 **강조**
> 출처
~ 00:12

## "과업 단위로" | 둘째 장표
- a
## 99:00 | 영상 밖
## 모름 | 시각 없음
"""


def test_parse_slides_times_phrases_and_limits():
    slides, warnings = parse_slides(MD, WS, 60.0, 15.0)
    assert [(s["id"], s["start"], s["end"], s["title"]) for s in slides] == [("slide01", 5.0, 12.0, "첫 장표"), ("slide02", 20.7, 35.7, "둘째 장표")]
    assert slides[0]["bullets"] == ["항목 **강조**"] and slides[0]["note"] == "출처"
    assert len(warnings) == 2
    # 끝 시각이 없으면 다음 장표 전까지만
    slides, _ = parse_slides("## 00:05 | a\n## 00:09 | b\n", WS, 60.0, 15.0)
    assert (slides[0]["end"], slides[1]["end"]) == (9.0, 24.0)


def test_parse_statement_and_footage_scenes():
    md = "## 00:05 | [C] 문장 **강조**\n> 부연\n## 00:20 | [D: city.mp4] 설명\n> 출처\n## 00:30 | [D] 파일 없음\n"
    slides, warnings = parse_slides(md, WS, 60.0, 8.0)
    assert [(s["layout"], s["title"], s.get("file")) for s in slides] == [("C", "문장 **강조**", None), ("D", "설명", "city.mp4")]
    assert slides[0]["note"] == "부연" and len(warnings) == 1


def test_ramp_is_smooth_and_bounded():
    expr = _ramp(4.0, 16.0, 0.5)

    def at(t):
        clip = lambda x, a, b: max(a, min(b, x))
        store = {}
        st = lambda i, v: store.__setitem__(i, v) or v
        return eval(expr, {"clip": clip, "min": min, "st": st, "ld": lambda i: store[i], "t": t})

    assert [round(at(t), 3) for t in (3.9, 4.0, 4.25, 4.5, 10, 15.75, 16.0, 17)] == [0, 0, 0.5, 1, 1, 0.5, 0, 0]


def test_slide_png_uses_brand_tokens(cfg, tmp_path):
    pytest.importorskip("PIL")
    try:
        compose.font_file(cfg.style_cfg, True)
    except RuntimeError:
        pytest.skip("한글 폰트 없음")
    from PIL import Image

    slide = {"title": "제목", "bullets": ["항목 **강조**"], "note": ""}
    img = np.array(Image.open(compose.draw_slide(cfg.style_cfg, slide, 640, 360, "longform", tmp_path / "s.png")))
    colors = {tuple(c) for c in img[img[..., 3] == 255][:, :3]}
    assert compose._rgb(cfg.style_cfg.brand.accent) in colors and compose._rgb(cfg.style_cfg.brand.text) in colors
    assert img[..., 3][:, 400:].max() == 0  # 장표는 왼쪽 영역 안에 머문다(오른쪽은 인물 자리)
    bg = np.array(Image.open(compose.draw_background(cfg.style_cfg, 320, 180, tmp_path / "bg.png")))
    assert bg[90, 160].sum() > bg[2, 2].sum()  # 가운데가 더 밝다


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg 필요")
def test_layout_pipeline_composites_person_and_slide(cfg, monkeypatch):
    """배경 제거 모델만 가짜(가운데 사각형)로 바꾸고 나머지는 실제로 돌린다."""
    pytest.importorskip("PIL")
    try:
        compose.font_file(cfg.style_cfg, True)
    except RuntimeError:
        pytest.skip("한글 폰트 없음")
    from PIL import Image

    from tests.test_pipeline_e2e import make_project

    class Box:
        def __init__(self, *a):
            pass

        def __call__(self, frame):
            a = np.zeros(frame.shape[:2], np.uint8)
            h, w = a.shape
            a[h // 4 :, w * 2 // 5 : w * 3 // 5] = 255
            return a

    monkeypatch.setitem(matte.BACKENDS, "rvm", Box)
    cfg.layout.enabled = True
    proj = make_project(cfg)
    pipeline.approve(proj, "cuts")
    pipeline.build(proj)
    st = proj.read("matte.json")
    assert abs(st["person"]["cx"] - 0.5) < 0.02 and abs(st["person"]["top"] - 0.25) < 0.03
    assert proj.p("slides.md").exists() and proj.read("scenes.json")["slides"] == []  # 틀만 있고 장표는 없다

    with proj.p("slides.md").open("a", encoding="utf-8") as f:
        f.write("\n## 00:02 | 테스트 장표\n- 항목\n~ 00:10\n")
    pipeline.build(proj, "scenes")
    assert not proj.done("final_review") and len(proj.read("scenes.json")["slides"]) == 1
    pipeline.approve(proj, "final")
    res = {r["id"]: r for r in pipeline.final_render(proj, ["youtube"])}
    out = res["longform"]["file"]
    assert res["longform"]["reframe"]["mode"] == "layout"

    def frame(t):
        import subprocess

        raw = subprocess.run(["ffmpeg", "-v", "error", "-ss", str(t), "-i", out, "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
        return np.frombuffer(raw, np.uint8).reshape(360, 640, 3).astype(int)

    bg = np.array(compose._rgb(cfg.style_cfg.brand.background))
    is_bg = lambda px: np.abs(px - bg).max() < 22
    a, b = frame(1.0), frame(6.0)
    assert not is_bg(a[200, 320]) and is_bg(a[200, 500]) and is_bg(a[20, 20])  # A: 인물 가운데, 원래 배경은 사라졌다
    assert is_bg(b[200, 320]) and not is_bg(b[200, 505])  # B: 인물이 오른쪽으로 비켰다
    assert (np.abs(b[60:160, 40:330] - bg).max(axis=2) > 60).mean() > 0.01  # 왼쪽에 장표 글자가 있다
    assert abs(ff.probe(out)["duration"] - proj.read("edl.json")["duration"]) < 0.2

    # C(풀스크린 문장)와 D(자료 화면)는 인물 위를 덮는다. 없는 자료 파일은 건너뛴다.
    import subprocess

    cfg.path("assets_dir").mkdir()
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x240:d=2", str(cfg.path("assets_dir") / "red.mp4")], check=True)
    with proj.p("slides.md").open("a", encoding="utf-8") as f:
        f.write("## 00:12 | [C] 큰 문장\n~ 00:16\n## 00:18 | [D: red.mp4] 자료\n> 출처\n~ 00:23\n## 00:25 | [D: none.mp4]\n")
    pipeline.build(proj, "scenes")
    assert [s["layout"] for s in proj.read("scenes.json")["slides"]] == ["B", "C", "D"]
    pipeline.approve(proj, "final")
    out = pipeline.final_render(proj, ["youtube"])[0]["file"]
    c, dd = frame(14.0), frame(19.0)
    assert is_bg(c[300, 320]) and (np.abs(c[140:220, 100:540] - bg).max(axis=2) > 60).mean() > 0.01  # 인물 대신 문장
    assert dd[100, 320, 0] > 180 and dd[100, 320, 1] < 60  # 자료 화면(빨강)이 화면을 채운다
    assert not is_bg(frame(22.0)[100, 320]) and frame(22.0)[100, 320, 0] > 150  # 자료가 짧아도 마지막 프레임 유지
    # 카드뉴스: 표지 + B·C 장면
    files = compose.cards(proj)
    assert [f.name for f in files] == ["01.png", "02.png", "03.png"] and Image.open(files[1]).size == (1080, 1350)

    # 검수 화면에서 장표 저장 → 장면만 다시 해석되고 미리보기·승인은 무효
    from autoedit.review.server import build_state, save_slides

    state = build_state(proj)
    assert state["layout"] and "테스트 장표" in state["slides_md"]
    res = save_slides(proj, {"text": "## 00:02 | 바꾼 장표\n- a\n## 모름 | x\n"})
    assert res["ok"] and res["slides"] == 1 and len(res["warnings"]) == 1 and res["next"] == "preview"

    # LLM 초안: 대본에 없는 문구를 기준으로 삼은 장면은 버린다
    from autoedit import llm

    def fake(cfg_, system, prompt, schema):
        return schema(scenes=[
            {"layout": "B", "quote": "전략은 방향을", "title": "전략의 **역할**", "bullets": ["방향", "속도"]},
            {"layout": "C", "quote": "대본에 없는 말", "title": "지어낸 문장"},
        ])

    monkeypatch.setattr(llm, "ask", fake)
    assert compose.draft_slides(proj) == '## "전략은 방향을" | 전략의 **역할**\n- 방향\n- 속도\n'

    thumb = compose.thumbnail(proj, "큰 **문구**")
    assert thumb.exists() and Image.open(thumb).size == (1280, 720)
