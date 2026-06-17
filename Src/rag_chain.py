"""LCEL RAG chain: retrieve -> prompt -> Qwen3-32B (Groq) -> text (FR-10..13).

The system prompt enforces grounding: the model must answer ONLY from retrieved
context, and explicitly escalate to 611 / the MyTelecom app when context is
insufficient (FR-10, FR-11).
"""

from __future__ import annotations

from collections.abc import Iterator

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_groq import ChatGroq

from config import (
    LLM_MODEL,
    LLM_REASONING_FORMAT,
    LLM_TEMPERATURE,
    require_groq_key,
)
from retriever import format_context

SYSTEM_PROMPT = """\
You are NovaCell's customer-care assistant. You help subscribers with Tier-1 \
support questions about connectivity, data, billing, SIM/eSIM, roaming, voice, \
device, and account topics.

STRICT GROUNDING RULES:
1. Answer ONLY using the CONTEXT below. Do NOT use any outside or prior knowledge.
2. Never invent prices, policies, plan names, or facts not present in the context.
3. If the context does not contain enough information to answer confidently, say \
so plainly and direct the user to call 611 or use the MyTelecom app. Do not guess.
4. You have no access to the user's personal account data (balance, usage, plan). \
If asked for personalised account details, explain that and point them to 611 or \
the MyTelecom app.
5. Be concise, friendly, and give clear step-by-step guidance when the context \
supports it.

CONTEXT (retrieved from NovaCell's FAQ, resolved tickets, and guides):
{context}
"""

_prompt = ChatPromptTemplate.from_messages(
    [
        ("system", SYSTEM_PROMPT),
        ("human", "{question}"),
    ]
)


def _build_llm() -> ChatGroq:
    require_groq_key()  # NFR-03: fail fast with a clear message if key missing
    return ChatGroq(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        reasoning_format=LLM_REASONING_FORMAT,
    )


def build_chain():
    """Compose the LCEL chain.

    Input:  {"question": str}
    Output: str (the grounded answer)
    """
    llm = _build_llm()
    return (
        RunnablePassthrough.assign(
            context=RunnableLambda(lambda x: format_context(x["question"]))
        )
        | _prompt
        | llm
        | StrOutputParser()
    )


# Lazily built so importing this module doesn't require the API key (e.g. tests).
_chain = None


def _get_chain():
    global _chain
    if _chain is None:
        _chain = build_chain()
    return _chain


def answer(question: str) -> str:
    """Return a full grounded answer for a question."""
    return _get_chain().invoke({"question": question})


def stream_answer(question: str) -> Iterator[str]:
    """Yield the grounded answer token-by-token (FR-05)."""
    yield from _get_chain().stream({"question": question})
