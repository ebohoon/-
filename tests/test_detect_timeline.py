from autoedit.config import DetectCfg
from autoedit.detect import islands, suspicious_islands, protect_words, build_candidates, detect_fillers, detect_repeats, detect_restarts, detect_silence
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
    out = remap_words(ws, tm, spoken_cuts=[(1.0, 5.0)])
    assert [(w["text"], w["start"], w["end"], w["src_i"]) for w in out] == [("가", 0.2, 0.6, 0), ("다", 1.5, 2.0, 2)]


def test_word_on_silence_cut_edge_is_kept_not_dropped():
    # Whisper 가 단어 시작을 0.3초 이르게 잡아 무음 컷(0~2.77)에 걸린 경우
    tm = TimeMap([(2.76, 10.0)])
    ws = words(("As", 2.5, 2.7), ("a", 2.8, 2.9), ("kid,", 2.9, 3.3), ("먼말", 20.0, 20.5))
    out = remap_words(ws, tm)
    assert [w["text"] for w in out] == ["As", "a", "kid,"]  # 멀리 떨어진 단어만 사라진다
    assert out[0]["start"] == 0.0 and out[0]["start"] <= out[1]["start"]
    # 같은 위치라도 말을 지운 컷이면 사라진다
    assert [w["text"] for w in remap_words(ws, tm, spoken_cuts=[(2.4, 2.75)])] == ["a", "kid,"]


def test_repeat_inside_repeated_phrase_is_reported_once():
    ws = words(*[("blah,", i * 0.3, i * 0.3 + 0.25) for i in range(6)], ("끝.", 2.0, 2.3))
    c = detect_repeats(ws, D.repeat)
    assert len(c) == 1 and c[0]["default"] == "keep"  # 강조 반복은 기본 유지


def test_emphasis_repeat_defaults_to_keep_but_stutter_cuts():
    ws = words(("정말", 0, 0.3), ("정말", 0.4, 0.7), ("중요합니다.", 0.8, 1.4), ("그래서", 2, 2.3), ("그래서", 2.4, 2.7), ("끝.", 2.8, 3.0))
    assert [x["default"] for x in detect_repeats(ws, D.repeat)] == ["keep", "cut"]


def test_overlapping_restart_and_repeat_are_merged():
    ws = words(("추운가요?", 0, 0.5), ("밖이", 1.0, 1.3), ("추운가요?", 1.4, 1.9), ("밖이", 2.5, 2.8), ("추운가요?", 2.9, 3.4), ("네.", 4, 4.2))
    c = build_candidates(ws, [], 5.0, D)
    spans = [(x["start"], x["end"]) for x in c if x["type"] in ("repeat", "restart")]
    assert all(not (a[0] <= b[0] and b[1] <= a[1]) for a in spans for b in spans if a != b)


def test_recognised_words_are_never_treated_as_silence():
    # 80~101초가 음량 기준으로는 무음이지만 85~98초에 말이 인식됐다
    ws = words(*[("말", 85 + i, 85.6 + i) for i in range(13)])
    out = protect_words([(80.0, 101.0), (110.0, 113.0)], ws, 0.7)
    assert out[0] == (80.0, 85.0) and out[-2] == (97.6, 101.0) and out[-1] == (110.0, 113.0)
    assert all(not (s < w["end"] and w["start"] < e) for s, e in out for w in ws)
    # 인식 확신이 낮은 단어(환각 가능성)는 보호하지 않는다
    ghost = [{"i": 0, "text": "음", "start": 111.0, "end": 111.5, "prob": 0.1}]
    assert protect_words([(110.0, 113.0)], ghost, 0.7) == [(110.0, 113.0)]


def test_islands_and_suspicious_detection():
    isl = islands([(0.0, 1.0), (5.0, 6.0), (8.2, 10.0), (14.0, 20.0)], 20.0)
    assert isl == [(1.0, 5.0), (6.0, 8.2), (10.0, 14.0)]
    normal = [("말", 1.0 + i * 0.5, 1.4 + i * 0.5) for i in range(8)]
    # 두 번째 덩어리(2.2초)에 단어가 하나뿐이고, 세 번째 덩어리의 첫 단어가 무음(9.0)에 놓였다
    ws = words(*normal, ("환자는", 6.2, 6.6), ("밀린말", 8.8, 9.2), *[("말", 10.0 + i * 0.5, 10.4 + i * 0.5) for i in range(8)])
    assert suspicious_islands(ws, isl, 0.8, 30) == [1, 2]
    assert suspicious_islands(words(*normal), [(1.0, 5.0)], 0.8, 30) == []
    assert suspicious_islands([], [(0.0, 300.0)], 0.8, 30) == []  # 긴 덩어리는 건드리지 않는다


def test_eos_flag_splits_sentences():
    from autoedit.ko import split_sentences

    ws = words(("그", 0, 0.2), ("환자는", 0.3, 0.7), ("그", 1.0, 1.2), ("환자는", 1.3, 1.7), ("왔다.", 1.8, 2.2))
    ws[1]["eos"] = True
    assert [s["text"] for s in split_sentences(ws)] == ["그 환자는", "그 환자는 왔다."]
    assert len(detect_restarts(ws, D.repeat)) == 1


def test_unclear_flags_implausibly_long_syllable():
    from autoedit.detect import detect_unclear

    ws = words(("겁니다.", 0, 0.5), ("규", 0.5, 1.8), ("40명의", 2.0, 5.5), ("음", 6.0, 7.4), ("환자는", 8.0, 8.5))
    assert [c["text"] for c in detect_unclear(ws)] == ["규", "음"]
    c = build_candidates(ws, [], 9.0, D)
    assert [(x["type"], x["text"]) for x in c] == [("unclear", "규"), ("filler", "음")]  # 추임새와 중복되지 않는다


def test_caption_corrections_keep_timing_of_untouched_words():
    from autoedit.timeline import apply_corrections, distribute

    old = "이 파티에는 천왕과 귀족 구성원만이".split()
    assert distribute(old, "이 파티에는 천황과 귀족 구성원만이".split()) == ["이", "파티에는", "천황과", "귀족", "구성원만이"]
    assert distribute(old, "이 파티에는 천황과 그 귀족 구성원만이".split()) == ["이", "파티에는", "천황과 그", "귀족", "구성원만이"]
    assert distribute(old, "이 파티에는 귀족 구성원만이".split()) == ["이", "파티에는", "", "귀족", "구성원만이"]
    assert distribute(old, "사실 이 파티에는 천왕과 귀족 구성원만이".split())[0] == "사실 이"
    assert " ".join(distribute(old, "전혀 다른 문장".split())).split() == ["전혀", "다른", "문장"]

    ws = words(("천왕과", 1.0, 2.0), ("귀족", 2.0, 2.5), ("지울말", 2.5, 3.0))
    out = apply_corrections(ws, {"0": "천황과 그", "2": ""})
    assert [(w["text"], w["start"], w["end"], w["src_i"]) for w in out] == [("천황과", 1.0, 1.75, 0), ("그", 1.75, 2.0, 0), ("귀족", 2.0, 2.5, 1)]
