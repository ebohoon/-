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


def remap_words(words: list[dict], tm: TimeMap) -> list[dict]:
    """편집본 기준 단어 목록. 중심이 잘린 구간에 있는 단어는 사라진 것으로 본다."""
    out = []
    for w in words:
        mid = (w["start"] + w["end"]) / 2
        i = tm.locate(mid)
        if i is None:
            continue
        ks, ke = tm.keeps[i]
        s = tm.offsets[i] + (max(w["start"], ks) - ks)
        e = tm.offsets[i] + (min(w["end"], ke) - ks)
        out.append({**w, "i": len(out), "src_i": w["i"], "start": round(s, 3), "end": round(max(e, s + 0.02), 3)})
    return out
