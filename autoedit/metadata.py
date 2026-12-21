"""[9] 유튜브 제목·설명·해시태그 생성. LLM 이 있으면 LLM, 없으면 대본 기반 초안."""

from __future__ import annotations

from pydantic import BaseModel

from . import llm
from .ko import split_sentences
from .project import Project


class ShortMeta(BaseModel):
    id: str
    title: str
    caption: str
    hashtags: list[str]


class VideoMeta(BaseModel):
    titles: list[str]
    description: str
    hashtags: list[str]
    shorts: list[ShortMeta]


def _clock(t: float) -> str:
    m, s = divmod(int(t), 60)
    h, m = divmod(m, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m}:{s:02d}"


def _tags(raw: list[str], fixed: list[str], limit: int) -> list[str]:
    out = []
    for t in [*fixed, *raw]:
        t = "#" + t.strip().lstrip("#").replace(" ", "")
        if len(t) > 1 and t not in out:
            out.append(t)
    return out[:limit]


def chapters(sents: list[dict], duration: float, min_gap: float = 60.0) -> list[dict]:
    """유튜브 챕터 초안. 첫 챕터는 0:00, 간격은 최소 1분."""
    if duration < 180 or not sents:
        return []
    out, last = [{"t": 0.0, "label": sents[0]["text"][:24]}], 0.0
    for s in sents:
        if s["start"] - last >= max(min_gap, duration / 8):
            out.append({"t": s["start"], "label": s["text"][:24]})
            last = s["start"]
    return out if len(out) >= 3 else []


def heuristic(sents: list[dict], keywords: list[str], shorts: list[dict], cfg) -> dict:
    lead = " ".join(s["text"] for s in sents[:3])
    kw = keywords[:3]
    titles = [sents[0]["text"].rstrip(".")[:40]] if sents else []
    if kw:
        titles.append(f"{kw[0]}, 무엇이 달라지는가")
        titles.append(" · ".join(kw))
    return {
        "titles": titles[: cfg.title_count],
        "description": lead,
        "hashtags": keywords[: cfg.hashtag_count],
        "shorts": [{"id": s["id"], "title": s["title"], "caption": s["title"], "hashtags": keywords[:5]} for s in shorts],
    }


def generate(sents: list[dict], keywords: list[str], shorts: list[dict], proj_cfg) -> tuple[dict, str]:
    cfg = proj_cfg.metadata
    transcript = "\n".join(f"[{_clock(s['start'])}] {s['text']}" for s in sents)
    short_txt = "\n".join(
        f"- {s['id']} ({_clock(s['start'])}~{_clock(s['end'])}): "
        + " ".join(x["text"] for x in sents if x["start"] >= s["start"] - 0.1 and x["end"] <= s["end"] + 0.3)
        for s in shorts
    )
    system = (
        "당신은 한국어 지식·인사이트 유튜브 채널의 콘텐츠 에디터다. 대본에 실제로 있는 내용만 근거로 쓴다. "
        f"채널 톤: {cfg.channel_tone}" + (f" 채널명: {cfg.channel_name}." if cfg.channel_name else "")
    )
    prompt = (
        "아래 대본으로 업로드용 메타데이터를 작성하라.\n"
        f"- titles: 서로 접근이 다른 제목 {cfg.title_count}개. 각 40자 이내. 검색 키워드를 앞쪽에 두되 과장·낚시·이모지 금지.\n"
        "- description: 첫 두 줄에 영상의 핵심 주장, 이어서 다루는 내용을 3~5개 항목으로. 해시태그와 타임스탬프는 넣지 않는다.\n"
        f"- hashtags: 주제어 중심 {cfg.hashtag_count}개. '#' 없이 단어만.\n"
        "- shorts: 숏폼 구간별로 id(그대로), title(40자 이내), caption(인스타그램 캡션 2~3문장), hashtags(5~8개).\n\n"
        f"[핵심 키워드] {', '.join(keywords) or '없음'}\n\n[대본]\n{transcript}\n\n[숏폼 구간]\n{short_txt or '없음'}"
    )
    res = llm.ask(proj_cfg.llm, system, prompt, VideoMeta)
    if res is None:
        return heuristic(sents, keywords, shorts, cfg), "heuristic"
    return res.model_dump(), "llm"


def metadata(proj: Project) -> dict:
    cfg = proj.cfg.metadata
    words = proj.read("transcript_edited.json")["words"]
    keywords = (proj.read("keywords.json") or {}).get("keywords", [])
    shorts = proj.read("shorts.json", [])
    sents = split_sentences(words)
    data, source = generate(sents, keywords, shorts, proj.cfg)
    duration = proj.read("edl.json")["duration"]
    by_id = {s["id"]: s for s in data.get("shorts", [])}
    meta = {
        "source": source,
        "titles": data["titles"],
        "title": data["titles"][0] if data["titles"] else proj.id,
        "description": data["description"].strip(),
        "hashtags": _tags(data["hashtags"], cfg.fixed_hashtags, cfg.hashtag_count),
        "chapters": chapters(sents, duration),
        "shorts": {
            s["id"]: {
                "title": by_id.get(s["id"], {}).get("title") or s["title"],
                "caption": by_id.get(s["id"], {}).get("caption") or s["title"],
                "hashtags": _tags(by_id.get(s["id"], {}).get("hashtags", keywords[:5]), cfg.fixed_hashtags, 8),
            }
            for s in shorts
        },
    }
    proj.write("metadata.json", meta)
    proj.mark("metadata")
    return meta


def upload_text(meta: dict, footer: str = "") -> str:
    """유튜브 업로드 창에 그대로 붙여 넣을 텍스트."""
    parts = [meta["title"], "", meta["description"]]
    if meta.get("chapters"):
        parts += ["", *[f"{_clock(c['t'])} {c['label']}" for c in meta["chapters"]]]
    if footer:
        parts += ["", footer.strip()]
    parts += ["", " ".join(meta["hashtags"])]
    if len(meta.get("titles", [])) > 1:
        parts += ["", "--- 제목 후보 ---", *meta["titles"]]
    return "\n".join(parts) + "\n"


def short_text(m: dict) -> str:
    return f"{m['title']}\n\n{m['caption']}\n\n{' '.join(m['hashtags'])}\n"
