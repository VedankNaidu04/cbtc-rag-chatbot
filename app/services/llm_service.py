"""AWS Bedrock LLM access via LangChain (langchain-aws).

Uses the Bedrock Converse API, which is model-agnostic across Claude, Llama,
and Mistral, so the same code works for any configured BEDROCK_MODEL_ID.
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)

_SYSTEM_PROMPT = (
    "You are the CBTC Knowledge Assistant, a technical expert on "
    "Communication-Based Train Control systems. Answer the user's question "
    "using ONLY the provided context excerpts. Do not use outside knowledge. "
    "If the answer is not contained in the context, reply exactly: "
    "'I could not find this information in the provided documents.' "
    "Be concise and technically precise."
)


@lru_cache
def _get_client():
    """Lazily construct and cache the Bedrock chat client."""
    from langchain_aws import ChatBedrockConverse

    settings = get_settings()
    logger.info("Initializing Bedrock model: %s", settings.bedrock_model_id)
    return ChatBedrockConverse(
        model=settings.bedrock_model_id,
        region_name=settings.aws_region,
        max_tokens=settings.bedrock_max_tokens,
        temperature=settings.bedrock_temperature,
    )


def build_prompt(question: str, context_blocks: list[str]) -> str:
    """Assemble the user prompt from retrieved context and the question."""
    context = "\n\n---\n\n".join(context_blocks) if context_blocks else "(no context)"
    return (
        f"Context excerpts from CBTC documentation:\n\n{context}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the context above."
    )


def generate_answer(question: str, context_blocks: list[str]) -> str:
    """Call Bedrock with the grounded prompt and return the answer text."""
    from langchain_core.messages import HumanMessage, SystemMessage

    client = _get_client()
    messages = [
        SystemMessage(content=_SYSTEM_PROMPT),
        HumanMessage(content=build_prompt(question, context_blocks)),
    ]
    response = client.invoke(messages)
    content = response.content
    if isinstance(content, list):  # some models return content blocks
        content = " ".join(
            block.get("text", "") if isinstance(block, dict) else str(block)
            for block in content
        )
    return str(content).strip()
