"""[7] 롱폼에서 숏폼 후보 추출. 문장 경계 단위로만 자른다(말이 중간에 끊기지 않게)."""

from __future__ import annotations

import re

from pydantic import BaseModel

from . import llm
from .keywords import match_keyword
from .ko import has_number, norm, split_sentences
from .project import Project

_HOOK = re.compile(r"왜|어떻게|무엇|뭘까|일까|인가|이유|비밀|핵심|중요|실수|착각|오해|진짜|사실은|방법|차이|결정적|반드시|절대|가장")
_CONTRAST = re.compile(r"하지만|그런데|오히려|반대로|의외로|문제는|사실")
_DEPENDENT = re.compile(r"^(그리고|그래서|그러면|그럼|또|또한|근데|그런데|그러니까|그니까|그래도|이것|그것|이건|그건|이런|그런|아까|앞서)")
_CONCLUDE = re.compile(r"결국|결론|정리하면|핵심은|그래서|따라서|그게|이게|입니다|합니다|거예요|겁니다|됩니다|세요|니다")


def _score(sents: list[dict], i: int, j: int, keywords: list[str], cfg) -> tuple[float, list[str]]:
    first, last = sents[i], sents[j]
    dur = last["end"] - first["start"]
    why, score = [], 0.0
    ft = first["text"]
    if ft.rstrip().endswith("?") or _HOOK.search(ft):
        score += 3.0
        why.append("도입부가 질문·핵심어로 시작")
    if _CONTRAST.search(ft):
        score += 1.0
        why.append("통념을 뒤집는 도입")
    if has_number(ft):
        score += 1.0
        why.append("구체적 숫자")
    if _DEPENDENT.search(norm(ft)):
        score -= 3.0  # 앞 문맥 없이는 이해되지 않는 시작
    if _CONCLUDE.search(last["text"]):
        score += 1.5
        why.append("결론으로 마무리")
    text = " ".join(s["text"] for s in sents[i : j + 1])
    hits = {k for tok in text.split() if (k := match_keyword(tok, keywords))}
    if hits:
        score += min(3.0, 0.8 * len(hits))
        why.append("핵심 키워드 " + ", ".join(sorted(hits)[:3]))
    score -= abs(dur - cfg.target_duration) / cfg.target_duration * 2.0
    return score, why


def heuristic_candidates(sents: list[dict], keywords: list[str], cfg) -> list[dict]:
    scored = []
    for i in range(len(sents)):
        for j in range(i, len(sents)):
            dur = sents[j]["end"] - sents[i]["start"]
            if dur > cfg.max_duration:
                break
            if dur < cfg.min_duration:
                continue
            s, why = _score(sents, i, j, keywords, cfg)
            scored.append((s, i, j, why))
    scored.sort(key=lambda x: -x[0])
    picked: list[tuple] = []
    for s, i, j, why in scored:
        if len(picked) >= cfg.count_max:
            break
        # 이미 고른 구간과 겹치면 같은 내용이므로 건너뛴다.
        if any(not (j < pi or i > pj) for _, pi, pj, _ in picked):
            continue
        picked.append((s, i, j, why))
    picked.sort(key=lambda x: x[1])
    return [
        {
            "start": sents[i]["start"],
            "end": sents[j]["end"],
            "title": _title_from(sents[i]["text"]),
            "reason": " · ".join(why) or "길이·완결성 기준",
            "score": round(s, 2),
        }
        for s, i, j, why in picked
    ]


def _title_from(text: str, limit: int = 16) -> str:
    t = re.sub(r"[.!…]+$", "", text.strip())
    if len(t) <= limit:
        return t
    cut = t[:limit].rsplit(" ", 1)[0]
    return cut or t[:limit]


# ---------------------------------------------------------------- LLM
class ShortPick(BaseModel):
    first_sentence: int
    last_sentence: int
    title: str
    reason: str


class ShortPicks(BaseModel):
    picks: list[ShortPick]


def llm_candidates(sents: list[dict], cfg, proj_cfg) -> list[dict] | None:
    listing = "\n".join(f"[{s['i']}] ({s['start']:.1f}~{s['end']:.1f}s) {s['text']}" for s in sents)
    system = (
        "당신은 지식·인사이트 채널의 숏폼 편집자다. 롱폼 대본에서 그 자체로 완결된 통찰이 담긴 구간을 고른다. "
        f"채널 톤: {proj_cfg.metadata.channel_tone}"
    )
    prompt = (
        f"아래는 문장 번호와 시각이 붙은 대본이다. 숏폼으로 쓸 구간을 {cfg.count_min}~{cfg.count_max}개 골라라.\n"
        f"- 각 구간은 연속된 문장이며 길이는 {cfg.min_duration:.0f}~{cfg.max_duration:.0f}초.\n"
        "- 앞 문맥 없이도 이해되는 문장으로 시작하고, 결론이 나는 문장으로 끝난다.\n"
        "- 구간끼리 겹치지 않는다.\n"
        "- title 은 화면 상단에 올릴 16자 이내의 담백한 한 줄. 과장·낚시 금지.\n"
        "- reason 은 왜 이 구간이 숏폼으로 적합한지 한 문장.\n\n"
        f"{listing}"
    )
    res = llm.ask(proj_cfg.llm, system, prompt, ShortPicks)
    if res is None:
        return None
    out = []
    for p in res.picks:
        if not (0 <= p.first_sentence <= p.last_sentence < len(sents)):
            continue
        start, end = sents[p.first_sentence]["start"], sents[p.last_sentence]["end"]
        # 모델이 길이 제약을 어겼으면 문장 단위로 줄인다.
        j = p.last_sentence
        while end - start > cfg.max_duration and j > p.first_sentence:
            j -= 1
            end = sents[j]["end"]
        if end - start < cfg.min_duration * 0.6 or any(not (end <= o["start"] or start >= o["end"]) for o in out):
            continue
        out.append({"start": start, "end": end, "title": p.title.strip(), "reason": p.reason.strip(), "score": None})
    return out or None


def shorts(proj: Project) -> list[dict]:
    cfg = proj.cfg.shorts
    words = proj.read("transcript_edited.json")["words"]
    keywords = (proj.read("keywords.json") or {}).get("keywords", [])
    sents = split_sentences(words)
    cands = llm_candidates(sents, cfg, proj.cfg)
    source = "llm"
    if cands is None:
        cands, source = heuristic_candidates(sents, keywords, cfg), "heuristic"
    cands.sort(key=lambda c: c["start"])
    for n, c in enumerate(cands, 1):
        c.update(id=f"s{n}", start=round(c["start"], 3), end=round(c["end"] + 0.15, 3), selected=True, source=source)
    proj.write("shorts.json", cands)
    proj.mark("shorts")
    return cands
