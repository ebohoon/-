"""LLM 연동(선택). provider 가 none 이거나 호출이 실패하면 None 을 돌려주고 휴리스틱으로 대체한다."""

from __future__ import annotations

import logging
from typing import TypeVar

from pydantic import BaseModel

from .config import LLMCfg

log = logging.getLogger("autoedit.llm")
T = TypeVar("T", bound=BaseModel)

FALLBACK_BETA = "server-side-fallback-2026-07-01"


def ask(cfg: LLMCfg, system: str, prompt: str, schema: type[T]) -> T | None:
    """구조화 출력으로 한 번 묻는다. 결과는 schema 인스턴스."""
    if cfg.provider != "anthropic":
        return None
    try:
        import anthropic
    except ImportError:
        log.warning("anthropic 패키지가 없어 LLM 단계를 건너뜁니다: pip install 'autoedit[llm]'")
        return None
    try:
        client = anthropic.Anthropic()
        response = client.beta.messages.parse(
            model=cfg.model,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            output_format=schema,
            output_config={"effort": cfg.effort},
            # 안전 분류기가 요청을 거절하면 서버가 대체 모델로 같은 요청을 다시 실행한다.
            betas=[FALLBACK_BETA],
            fallbacks="default",
        )
    except anthropic.AuthenticationError:
        log.warning("Anthropic 인증 실패. `ant auth login` 또는 ANTHROPIC_API_KEY 를 확인하세요.")
        return None
    except anthropic.RateLimitError:
        log.warning("Anthropic 요청 한도 초과. 휴리스틱 결과로 대체합니다.")
        return None
    except anthropic.APIStatusError as e:
        log.warning("Anthropic API 오류 (%s): %s", e.status_code, e.message)
        return None
    except anthropic.APIConnectionError:
        log.warning("Anthropic 연결 실패. 휴리스틱 결과로 대체합니다.")
        return None
    if response.stop_reason == "refusal":
        log.warning("모델이 요청을 거절했습니다. 휴리스틱 결과로 대체합니다.")
        return None
    if response.stop_reason == "max_tokens" or response.parsed_output is None:
        log.warning("LLM 응답이 완결되지 않았습니다. 휴리스틱 결과로 대체합니다.")
        return None
    return response.parsed_output
