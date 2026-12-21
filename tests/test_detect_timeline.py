from autoedit.config import DetectCfg
from autoedit.detect import build_candidates, detect_fillers, detect_repeats, detect_restarts, detect_silence
from autoedit.edit import approved_cuts
from autoedit.timeline import TimeMap, keeps_from_cuts, merge_cuts, remap_words

from .conftest import words

D = DetectCfg()


def test_silence_keeps_breath_padding_and_trims_edges():
    c = detect_silence([(0.0, 1.0), (5.0, 7.0), (9.0, 10.0)], 10.0, D.silence)
    assert [(x["start"], x["end"]) for x in c] == [(0.0, 0.82), (5.18, 6.82), (9.18, 10.0)]


def test_short_silence_is_ignored_after_padding():
    assert detect_silence([(3.0, 3.5)], 10.0, D.silence) == []


def test_fillers_strict_cut_soft_keep():
    ws = words(("음", 0.0, 0.3), ("오늘은", 0.5, 1.0), ("이제", 1.1, 1.4), ("시작합니다.", 1.5, 2.2))
    c = detect_fillers(ws, D.filler)
    assert [(x["text"], x["default"]) for x in c] == [("음", "cut"), ("이제", "keep")]
    assert c[0]["end"] <= ws[1]["start"]  # 다음 단어를 침범하지 않는다


def test_repeat_removes_earlier_occurrences():
    ws = words(("그래서", 0, 0.4), ("그래서", 0.5, 0.9), ("그래서", 1.0, 1.4), ("결론은", 1.5, 2.0))
    c = detect_repeats(ws, D.repeat)
    assert len(c) == 1 and c[0]["start"] == 0 and c[0]["end"] == 1.0


def test_repeat_ngram():
    ws = words(("우리가", 0, 0.4), ("이걸", 0.5, 0.8), ("우리가", 1.0, 1.4), ("이걸", 1.5, 1.8), ("봅니다.", 1.9, 2.4))
    c = detect_repeats(ws, D.repeat)
    assert len(c) == 1 and c[0]["end"] == 1.0 and c[0]["text"] == "우리가 이걸"


def test_restart_cuts_first_attempt():
    ws = words(
        ("입시에서", 0, 0.5), ("중요한", 0.6, 1.0), ("것은", 1.1, 1.4),
        ("입시에서", 2.6, 3.1), ("중요한", 3.2, 3.6), ("것은", 3.7, 4.0), ("방향입니다.", 4.1, 4.9),
        ("다음", 5.2, 5.5), ("주제입니다.", 5.6, 6.2),
    )
    c = detect_restarts(ws, D.repeat)
    assert len(c) == 1 and c[0]["start"] == 0 and c[0]["end"] == 2.6


def test_unrelated_sentences_not_flagged():
    ws = words(("첫째는", 0, 0.5), ("방향입니다.", 0.6, 1.2), ("둘째는", 1.5, 2.0), ("속도입니다.", 2.1, 2.8))
    assert detect_restarts(ws, D.repeat) == []


def test_build_assigns_ids_sorted():
    ws = words(("음", 2.0, 2.3), ("네.", 2.5, 2.8))
    c = build_candidates(ws, [(0.0, 1.9)], 5.0, D)
    assert [x["id"] for x in c] == ["c0000", "c0001"] and c[0]["type"] == "silence"


def test_approved_cuts_respects_decisions_and_manual():
    cands = [
        {"id": "a", "start": 0, "end": 1, "default": "cut"},
        {"id": "b", "start": 2, "end": 3, "default": "cut"},
        {"id": "c", "start": 4, "end": 5, "default": "keep"},
    ]
    review = {"decisions": {"b": "keep", "c": "cut"}, "adjust": {"a": [0, 0.5]}, "manual": [{"start": 8, "end": 9}]}
    assert approved_cuts(cands, review) == [(0, 0.5), (4, 5), (8, 9)]


def test_merge_and_keeps_snap_to_frames():
    assert merge_cuts([(1, 2), (1.5, 3), (5, 4)], 10) == [(1, 3)]
    keeps = keeps_from_cuts([(1.01, 2.02), (2.1, 5.0)], 10.0, 25.0, min_keep=0.3)
    assert keeps == [(0.0, 1.0), (5.0, 10.0)]  # 0.08초짜리 조각은 버려진다


def test_timemap_roundtrip_and_remap():
    tm = TimeMap([(0.0, 1.0), (5.0, 10.0)])
    assert tm.duration == 6.0
    assert tm.map(0.5) == 0.5 and tm.map(3.0) is None and tm.map(6.0) == 2.0
    assert tm.map_clamped(3.0) == 1.0
    assert tm.to_source(2.0) == 6.0
    ws = words(("가", 0.2, 0.6), ("나", 2.0, 2.5), ("다", 5.5, 6.0))
    out = remap_words(ws, tm)
    assert [(w["text"], w["start"], w["end"], w["src_i"]) for w in out] == [("가", 0.2, 0.6, 0), ("다", 1.5, 2.0, 2)]
