"""핵심 키워드 추출. kiwipiepy 가 있으면 명사 분석을, 없으면 조사 제거 휴리스틱을 쓴다."""

from __future__ import annotations

import functools
from collections import Counter

from .ko import STOPWORDS, norm, strip_josa


@functools.lru_cache(maxsize=1)
def _kiwi():
    try:
        from kiwipiepy import Kiwi
    except ImportError:
        return None
    return Kiwi()


def _nouns_kiwi(words: list[dict]) -> list[str] | None:
    """어절마다 이어진 명사를 하나로 묶는다('인공'+'지능' → '인공지능')."""
    kiwi = _kiwi()
    if kiwi is None:
        return None
    out = []
    for w in words:
        cur = ""
        for t in kiwi.tokenize(w["text"]):
            if t.tag in ("NNG", "NNP", "SL"):
                cur += t.form.lower()
            else:
                if len(cur) >= 2:
                    out.append(cur)
                cur = ""
        if len(cur) >= 2:
            out.append(cur)
    return out


def extract_keywords(words: list[dict], top_k: int = 12, always: list[str] = (), never: list[str] = ()) -> list[str]:
    """영상 전체에서 반복적으로 등장하는 핵심어 목록(중요도 순)."""
    stems = _nouns_kiwi(words)
    if stems is None:
        stems = [strip_josa(w["text"]) for w in words]
    banned = STOPWORDS | {norm(x) for x in never}
    counts = Counter(s for s in stems if len(s) >= 2 and s not in banned and not s.isdigit())
    # 한 번만 나온 단어는 우연일 가능성이 높다. 긴 단어일수록 개념어일 확률이 높아 가중한다.
    scored = sorted(
        ((c * (1 + 0.15 * min(len(k), 6)), k) for k, c in counts.items() if c >= 2),
        reverse=True,
    )
    out = [norm(k) for k in always if norm(k)]
    for _, k in scored:
        if len(out) >= top_k + len(always):
            break
        if k not in out:
            out.append(k)
    return out


def match_keyword(token: str, keywords: list[str]) -> str | None:
    t = norm(token)
    for k in keywords:
        if t.startswith(k):
            return k
    return None
