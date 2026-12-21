import numpy as np

from autoedit.captions import build_cues, cues_for, mark_keywords, to_ass, to_srt
from autoedit.config import CaptionStyle, KeywordStyle, ReframeCfg, ShortsCfg, StyleCfg
from autoedit.keywords import extract_keywords, match_keyword
from autoedit.metadata import _tags, upload_text
from autoedit.reframe import crop_commands, crop_size, smooth_path
from autoedit.shorts import heuristic_candidates

from .conftest import words


def sentence(text, start, per=0.4):
    return [(t, start + i * per, start + i * per + per * 0.9) for i, t in enumerate(text.split())]


def lines(cue):
    return [" ".join(t["text"] for t in line) for line in cue["lines"]]


def test_cue_wraps_into_two_balanced_lines():
    ws = words(*sentence("입시에서 중요한 것은 공부의 양이 아니라 방향입니다.", 0))
    cues = build_cues(ws, CaptionStyle(max_chars=16, max_lines=2))
    assert len(cues) == 1
    assert lines(cues[0]) == ["입시에서 중요한 것은 공부의", "양이 아니라 방향입니다."]


def test_long_sentence_splits_evenly_without_orphan():
    ws = words(*sentence("많은 학생들이 하루 10시간을 공부하지만 전략 없이 같은 문제집만 반복합니다.", 0))
    cues = build_cues(ws, CaptionStyle(max_chars=10, max_lines=2))
    assert len(cues) >= 2
    assert all(sum(len(t["text"]) for l in c["lines"] for t in l) >= 4 for c in cues)  # 한 단어짜리 꼬리 없음
    assert all(len(x) <= 10 for c in cues for x in lines(c))


def test_cues_do_not_overlap_and_respect_min_duration():
    ws = words(*sentence("네.", 0.0), *sentence("다음 주제입니다.", 3.0))
    cues = build_cues(ws, CaptionStyle(min_duration=0.9, linger=0.25))
    assert cues[0]["end"] - cues[0]["start"] >= 0.9
    assert cues[0]["end"] <= cues[1]["start"]


def test_keyword_highlight_limits():
    ws = words(*sentence("전략 전략 전략 전략", 0, per=1.0), *sentence("30일 뒤의 전략", 30, per=1.0))
    ks = KeywordStyle(max_per_line=1, repeat_gap=20)
    cues = mark_keywords(build_cues(ws, CaptionStyle()), ["전략"], ks)
    flat = [t for c in cues for l in c["lines"] for t in l]
    assert [t["hl"] for t in flat[:4]] == [True, False, False, False]  # 줄당 1개
    assert flat[4]["hl"]  # 숫자 강조
    assert not flat[-1]["hl"]  # 같은 줄에 이미 강조가 있다


def test_extract_keywords_prefers_repeated_content_words():
    ws = words(*sentence("전략이 중요합니다. 전략을 세우면 데이터가 보입니다. 데이터는 그리고 그리고 전략입니다.", 0))
    kw = extract_keywords(ws, top_k=5)
    assert kw[0] == "전략" and "데이터" in kw and "그리고" not in kw
    assert match_keyword("전략입니다.", kw) == "전략"
    assert extract_keywords(ws, top_k=5, never=["데이터"]).count("데이터") == 0


def test_srt_and_ass_output():
    ws = words(*sentence("핵심은 데이터입니다.", 1.0))
    style = StyleCfg()
    cues = cues_for(ws, ["데이터"], style, "short", start=0.5, end=3.0)
    srt = to_srt(cues)
    assert srt.startswith("1\n00:00:00,500 --> ") and "핵심은 데이터입니다." in srt
    ass = to_ass(cues, style, 1080, 1920, "short", safe_bottom=0.2, title="제목{주입}")
    assert "PlayResY: 1920" in ass and "Style: Title" in ass
    assert "\\c&H8AC6E3&}데이터입니다." in ass  # #E3C68A → BGR
    assert "제목(주입)" in ass and "{주입}" not in ass
    assert f",{round((style.caption_short.bottom_margin + 0.2) * 1920)},1" in ass


def test_shorts_respect_duration_and_do_not_overlap():
    items, t = [], 0.0
    for n in range(30):
        text = "왜 전략이 중요할까요?" if n % 7 == 0 else f"이것은 {n}번째 설명 문장입니다."
        items += sentence(text, t)
        t += 4.0
    cfg = ShortsCfg(count_max=4, min_duration=20, max_duration=40, target_duration=30)
    from autoedit.ko import split_sentences

    cands = heuristic_candidates(split_sentences(words(*items)), ["전략"], cfg)
    assert 1 <= len(cands) <= 4
    assert all(20 <= c["end"] - c["start"] <= 40 for c in cands)
    assert all(a["end"] <= b["start"] for a, b in zip(cands, cands[1:]))
    assert cands[0]["reason"]


def test_crop_size_and_path():
    assert crop_size(1920, 1080, 1080, 1920) == (608, 1080)
    assert crop_size(1080, 1920, 1080, 1920) == (1080, 1920)
    cfg = ReframeCfg()
    still = smooth_path([], 2.0, 30, cfg)
    assert still.shape == (60, 2) and still[0, 0] == 0.5
    # 미세한 떨림은 데드존에 흡수되어 화면이 움직이지 않는다
    jitter = [(i * 0.2, 0.5 + (0.01 if i % 2 else -0.01), 0.4) for i in range(20)]
    assert np.ptp(smooth_path(jitter, 4.0, 30, cfg)[:, 0]) == 0
    # 큰 이동은 속도 제한 안에서 따라간다
    move = [(0.0, 0.2, 0.4), (1.0, 0.2, 0.4), (1.2, 0.8, 0.4), (6.0, 0.8, 0.4)]
    path = smooth_path(move, 6.0, 30, cfg)[:, 0]
    assert abs(path[0] - 0.2) < 0.01 and path[-1] > 0.7
    assert abs(path[1:] - path[:-1]).max() <= cfg.max_speed / 30 + 1e-9
    script, x0, _ = crop_commands(smooth_path(move, 6.0, 30, cfg), 30, 1920, 1080, 608, 1080, 0.5)
    assert x0 == round(0.2 * 1920 - 304) and script.count("crop x") > 10


def test_metadata_text():
    assert _tags(["#전략", "전략", "입시 전략"], ["AICC"], 3) == ["#AICC", "#전략", "#입시전략"]
    txt = upload_text({"title": "T", "description": "D", "hashtags": ["#a"], "chapters": [{"t": 75, "label": "L"}], "titles": ["T", "U"]}, "footer")
    assert txt.splitlines()[0] == "T" and "1:15 L" in txt and "footer" in txt and "#a" in txt
