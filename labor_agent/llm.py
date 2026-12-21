"""LLM·임베딩 클라이언트와 호출 헬퍼.

API 키 없이도 계산기·청킹은 테스트할 수 있도록 클라이언트는 처음 쓸 때 만든다.
"""

from __future__ import annotations

import re
from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel

from . import config

# gpt-5 이후·o 시리즈(추론 모델)는 temperature 지정을 거부할 수 있어 기본값을 쓴다.
_REASONING_MODEL = re.compile(r"(^|/)(o\d|gpt-[5-9])")


@lru_cache(maxsize=1)
def get_llm():
    kwargs = {"api_key": config.API_KEY, "timeout": 60, "max_retries": 3}
    if not _REASONING_MODEL.search(config.LLM_MODEL):
        kwargs["temperature"] = 0
    if config.PROVIDER == "azure":
        from langchain_openai import AzureChatOpenAI

        # base_url=None: 환경에 OPENAI_API_BASE가 남아 있으면 azure_endpoint와 충돌하므로 명시적으로 끈다
        return AzureChatOpenAI(
            azure_endpoint=config.BASE_URL,
            azure_deployment=config.LLM_MODEL,
            api_version=config.AZURE_API_VERSION,
            base_url=None,
            **kwargs,
        )
    from langchain_openai import ChatOpenAI

    return ChatOpenAI(model=config.LLM_MODEL, base_url=config.BASE_URL, **kwargs)


@lru_cache(maxsize=1)
def get_embeddings():
    # OpenAI가 아닌 서버는 토큰 ID 배열 입력을 받지 못하는 경우가 많아 원문 텍스트로 보낸다.
    kwargs = {"api_key": config.API_KEY, "timeout": 60, "max_retries": 3, "check_embedding_ctx_length": False}
    if config.PROVIDER == "azure":
        from langchain_openai import AzureOpenAIEmbeddings

        return AzureOpenAIEmbeddings(
            azure_endpoint=config.BASE_URL,
            azure_deployment=config.EMBEDDING_MODEL,
            api_version=config.AZURE_API_VERSION,
            base_url=None,
            **kwargs,
        )
    from langchain_openai import OpenAIEmbeddings

    return OpenAIEmbeddings(model=config.EMBEDDING_MODEL, base_url=config.BASE_URL, **kwargs)


def make_prompt(system: str, human: str) -> ChatPromptTemplate:
    return ChatPromptTemplate.from_messages([("system", system), ("human", human)])


def escape_braces(text: str) -> str:
    """프롬프트 '템플릿' 안에 넣을 임의 텍스트의 중괄호를 무력화한다 (템플릿 변수로 해석되지 않게)."""
    return text.replace("{", "{{").replace("}", "}}")


def structured(schema: type[BaseModel]):
    """구조화 출력 LLM. 기본값(json_schema)은 OpenAI 전용 기능이라
    Baze 같은 게이트웨이·Azure 구버전 API에서도 통하는 function calling 방식을 쓴다."""
    return get_llm().with_structured_output(schema, method="function_calling")


def ask_structured(prompt: ChatPromptTemplate, schema: type[BaseModel], inputs: dict):
    """구조화 출력 호출. 모델이 도구 호출 없이 답해 결과가 None이면 한 번 더 시도하고,
    그래도 없으면 None을 돌려준다 (호출하는 쪽에서 안전한 기본값을 쓴다).
    인증·잔액·네트워크 같은 API 오류는 숨기지 않고 그대로 올린다."""
    chain = prompt | structured(schema)
    for _ in range(2):
        result = chain.invoke(inputs)
        if result is not None:
            return result
    return None


def text_of(message) -> str:
    """AIMessage 본문을 문자열로 (모델에 따라 content가 블록 리스트로 오는 경우 대비)."""
    content = getattr(message, "content", message)
    if isinstance(content, list):
        return "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    return str(content or "")


def describe_error(e: Exception) -> str:
    """API 오류를 사용자가 바로 조치할 수 있는 안내문으로 바꾼다."""
    import openai

    if isinstance(e, openai.AuthenticationError):
        return f"API 키가 유효하지 않습니다 (401). {config.PROVIDER} 키와 API 주소 설정을 확인하세요."
    if isinstance(e, openai.PermissionDeniedError):
        return "이 키로는 해당 모델을 쓸 수 없습니다 (403). LLM_MODEL·EMBEDDING_MODEL 설정을 확인하세요."
    if isinstance(e, openai.NotFoundError):
        return (
            f"모델(배포)이나 API 주소를 찾을 수 없습니다 (404). LLM_MODEL={config.LLM_MODEL}, "
            f"EMBEDDING_MODEL={config.EMBEDDING_MODEL}, API 주소를 확인하세요."
        )
    if isinstance(e, openai.RateLimitError):
        return "요청 한도를 넘었습니다 (429). 잠시 후 다시 시도하세요."
    if isinstance(e, openai.APIStatusError) and e.status_code == 402:
        return "API 계정 잔액이 부족합니다 (402). 크레딧을 충전한 뒤 다시 시도하세요."
    # APITimeoutError는 APIConnectionError의 하위 클래스라 먼저 검사한다
    if isinstance(e, openai.APITimeoutError):
        return "API 응답 시간이 초과됐습니다. 잠시 후 다시 시도하세요."
    if isinstance(e, openai.APIConnectionError):
        return f"API 서버에 연결할 수 없습니다. 인터넷 연결과 API 주소({config.BASE_URL or '기본값'})를 확인하세요."
    if isinstance(e, openai.APIStatusError):
        return f"API 오류 ({e.status_code}): {e.message}"
    return f"{type(e).__name__}: {e}"
