"""컷 목록 ↔ 편집 타임라인 변환. 순수 함수만 둔다(테스트 용이)."""

from __future__ import annotations

from bisect import bisect_right


def merge_cuts(cuts: list[tuple[float, float]], duration: float) -> list[tuple[float, float]]:
    out: list[list[float]] = []
    for s, e in sorted((max(0.0, s), min(duration, e)) for s, e in cuts):
        if e <= s:
            continue
        if out and s <= out[-1][1] + 1e-6:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out]


def keeps_from_cuts(
    cuts: list[tuple[float, float]], duration: float, fps: float, min_keep: float = 0.3
) -> list[tuple[float, float]]:
    """남길 구간. 프레임 격자에 맞추고(영상·음성 길이 일치), 너무 짧은 조각은 버린다."""
    keeps, pos = [], 0.0
    for s, e in merge_cuts(cuts, duration):
        keeps.append((pos, s))
        pos = e
    keeps.append((pos, duration))
    snapped = []
    for s, e in keeps:
        s, e = round(s * fps) / fps, round(e * fps) / fps
        if e - s >= max(min_keep, 1.0 / fps):
            snapped.append((round(s, 6), round(e, 6)))
    return snapped


class TimeMap:
    """원본 시간 → 편집본 시간."""

    def __init__(self, keeps: list[tuple[float, float]]):
        self.keeps = keeps
        self.starts = [k[0] for k in keeps]
        self.offsets, acc = [], 0.0
        for s, e in keeps:
            self.offsets.append(acc)
            acc += e - s
        self.duration = acc

    def locate(self, t: float) -> int | None:
        i = bisect_right(self.starts, t) - 1
        if i >= 0 and t < self.keeps[i][1]:
            return i
        return None

    def map(self, t: float) -> float | None:
        i = self.locate(t)
        return None if i is None else self.offsets[i] + (t - self.keeps[i][0])

    def map_clamped(self, t: float) -> float:
        """잘린 구간 안의 시각은 바로 다음 남는 지점으로 붙인다."""
        m = self.map(t)
        if m is not None:
            return m
        i = bisect_right(self.starts, t)
        return self.offsets[i] if i < len(self.keeps) else self.duration

    def to_source(self, t: float) -> float:
        """편집본 시간 → 원본 시간."""
        i = max(0, bisect_right(self.offsets, t) - 1)
        return self.keeps[i][0] + (t - self.offsets[i])


def remap_words(words: list[dict], tm: TimeMap, spoken_cuts: list[tuple[float, float]] = ()) -> list[dict]:
    """편집본 기준 단어 목록.

    spoken_cuts(추임새·반복·수동 컷처럼 '말'을 지운 구간)에 중심이 있는 단어만 사라진다.
    무음 컷에 걸린 단어는 지우지 않는다. 무음은 실측이고 Whisper 의 단어 시각은 수백 ms
    어긋날 수 있으므로, 그 단어는 실제로는 바로 옆 남은 구간에서 발화된 것이다.
    """
    out = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        if any(s <= mid < e for s, e in spoken_cuts):
            continue
        i = tm.locate(mid)
        if i is None:
            # 가장 가까운 남은 구간 경계로 붙인다.
            nxt = bisect_right(tm.starts, mid)
            prev = nxt - 1
            d_next = tm.keeps[nxt][0] - mid if nxt < len(tm.keeps) else float("inf")
            d_prev = mid - tm.keeps[prev][1] if prev >= 0 else float("inf")
            if min(d_next, d_prev) > 1.0:
                continue  # 남은 구간과 너무 멀면 실제로 잘린 말이다
            i = nxt if d_next <= d_prev else prev
        ks, ke = tm.keeps[i]
        dur = max(0.15, min(w["end"], ke) - max(w["start"], ks))
        s = min(max(w["start"], ks), ke - 0.05)
        s_out = tm.offsets[i] + (s - ks)
        e_out = min(s_out + dur, tm.offsets[i] + (ke - ks))
        if out and s_out < out[-1]["start"]:
            s_out = out[-1]["start"]
        out.append({**w, "i": len(out), "src_i": w.get("src_i", w["i"]), "start": round(s_out, 3), "end": round(max(e_out, s_out + 0.02), 3)})
    return out


def apply_corrections(words: list[dict], corrections: dict[str, str]) -> list[dict]:
    """자막 교정을 원본 단어에 적용한다. 키는 원본 단어 번호.

    빈 문자열이면 단어를 지우고, 공백이 들어 있으면 글자 수 비율로 시간을 나눠 여러 단어로 만든다.
    음성·컷에는 영향이 없다(텍스트만 바뀐다).
    """
    out = []
    for w in words:
        text = corrections.get(str(w["i"]))
        if text is None:
            out.append({**w, "src_i": w["i"]})
            continue
        tokens = text.split()
        if not tokens:
            continue
        total, pos = sum(len(t) for t in tokens), w["start"]
        for t in tokens:
            d = (w["end"] - w["start"]) * len(t) / total
            out.append({**w, "text": t, "start": round(pos, 3), "end": round(pos + d, 3), "src_i": w["i"], "prob": 1.0})
            pos += d
    return out


def distribute(old: list[str], new: list[str]) -> list[str]:
    """고친 문장의 어절을 원래 단어 자리에 맞춰 담는다(자리마다 문자열 하나).

    바뀌지 않은 어절은 제자리에 두고, 끼워 넣은 어절은 바로 앞 단어 자리에 붙여
    나머지 단어의 타이밍이 밀리지 않게 한다. 지운 어절의 자리는 빈 문자열이 된다.
    """
    from difflib import SequenceMatcher

    slots: list[list[str]] = [[] for _ in old]
    if not old:
        return []
    for tag, i1, i2, j1, j2 in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag == "equal":
            for k in range(i2 - i1):
                slots[i1 + k].append(new[j1 + k])
        elif tag == "insert":
            # opcode 는 순서대로 오므로 맨 앞 삽입도 첫 자리에 먼저 들어간다.
            slots[max(0, i1 - 1)].extend(new[j1:j2])
        elif tag == "replace":
            n = i2 - i1
            for k, tok in enumerate(new[j1:j2]):
                slots[i1 + min(k, n - 1)].append(tok)
    return [" ".join(x) for x in slots]
