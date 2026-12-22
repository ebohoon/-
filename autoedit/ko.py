"""한국어 텍스트 유틸: 정규화, 문장 분리, 조사 제거, 불용어."""

from __future__ import annotations

import re

_PUNCT = re.compile(r"[^\w가-힣%]+", re.UNICODE)
_SENT_END = re.compile(r"[.?!…]+[\"')\]]*$")

# 긴 것부터 맞춰야 '에서는' 이 '는' 으로만 잘리지 않는다.
_JOSA = sorted(
    """은 는 이 가 을 를 의 에 에서 에게 한테 께 로 으로 와 과 도 만 까지 부터 보다 처럼 마다 라고 이라고 라는 이라는
    에서는 에는 에도 으로는 로는 으로도 이나 나 이란 란 이든 든 이며 며 이고 고 이다 입니다 이에요 예요 인데 인 일 였다 이었다
    이라 라 들 들은 들이 들을 들의 하고 이랑 랑 에서도 에게는 으로서 로서 으로써 로써 조차 밖에 뿐 요""".split(),
    key=len,
    reverse=True,
)

STOPWORDS = set(
    """그리고 그래서 그런데 하지만 그러나 그러면 그럼 또 또는 및 즉 이제 지금 정말 진짜 너무 아주 매우 조금 좀 약간 그냥 막 뭐
    이런 그런 저런 이것 그것 저것 이거 그거 저거 여기 거기 저기 우리 저희 제가 저는 나는 내가 여러분 사람 때문 경우 정도 부분
    하는 하고 해서 하면 했다 합니다 하는데 있는 있다 있습니다 없는 없다 같은 같다 같습니다 되는 된다 됩니다 한다 것 수 때 등 더 안 못
    어떤 무슨 이렇게 그렇게 저렇게 어떻게 왜 다시 계속 많이 많은 가장 제일 모든 각 여러 다른 대한 대해 통해 위해 따라 관련 오늘 이번
    중요 필요 가능 생각 얘기 이야기 말씀 말 거 게 건 걸 뭔가 사실 일단 근데 그니까 그러니까 그래도 그렇죠 그죠 네 예 아니 맞아요""".split()
)

_NUMBER = re.compile(r"\d")


def norm(token: str) -> str:
    """비교용 정규화: 문장부호 제거 + 소문자."""
    return _PUNCT.sub("", token).lower()


def is_sentence_end(token: str) -> bool:
    return bool(_SENT_END.search(token.strip()))


def strip_josa(token: str) -> str:
    """어절에서 조사·어미를 떼어 핵심어를 얻는 가벼운 휴리스틱."""
    t = norm(token)
    for j in _JOSA:
        if len(t) - len(j) >= 2 and t.endswith(j):
            return t[: -len(j)]
    return t


def has_number(token: str) -> bool:
    return bool(_NUMBER.search(token))


def split_sentences(words: list[dict], max_gap: float = 0.9) -> list[dict]:
    """단어 목록을 문장으로 묶는다. 문장부호 또는 긴 쉼이 경계."""
    sentences: list[dict] = []
    cur: list[dict] = []
    for idx, w in enumerate(words):
        cur.append(w)
        nxt = words[idx + 1] if idx + 1 < len(words) else None
        gap = (nxt["start"] - w["end"]) if nxt else 0
        if nxt is None or w.get("eos") or is_sentence_end(w["text"]) or gap > max_gap:
            sentences.append(
                {
                    "i": len(sentences),
                    "start": cur[0]["start"],
                    "end": cur[-1]["end"],
                    "text": " ".join(x["text"] for x in cur),
                    "words": [x["i"] for x in cur],
                }
            )
            cur = []
    return sentences
