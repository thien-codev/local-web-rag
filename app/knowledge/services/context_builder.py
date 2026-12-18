import json
import math

from app.knowledge.schemas.knowledge import (
    ContextSource,
    KnowledgeContext,
    KnowledgeEvidence,
    KnowledgeResult,
)


class ContextBuilder:
    """Build a bounded, citation-aware context for an LLM."""

    def __init__(
        self,
        max_context_tokens: int = 4000,
        max_evidence: int = 10,
        chars_per_token: int = 4,
    ) -> None:
        if max_context_tokens < 1:
            raise ValueError(
                "max_context_tokens must be greater than zero"
            )

        if max_evidence < 1:
            raise ValueError(
                "max_evidence must be greater than zero"
            )

        if chars_per_token < 1:
            raise ValueError(
                "chars_per_token must be greater than zero"
            )

        self.max_context_tokens = max_context_tokens
        self.max_evidence = max_evidence
        self.chars_per_token = chars_per_token

    def build(
        self,
        result: KnowledgeResult,
    ) -> KnowledgeContext:
        blocks: list[str] = []
        sources: list[ContextSource] = []

        estimated_tokens = 0
        omitted_count = 0

        for evidence in result.evidence:
            if len(sources) >= self.max_evidence:
                omitted_count += 1
                continue

            citation_id = f"S{len(sources) + 1}"

            block = self._format_evidence(
                citation_id,
                evidence,
            )

            block_tokens = self._estimate_tokens(block)

            if (
                estimated_tokens + block_tokens
                > self.max_context_tokens
            ):
                omitted_count += 1
                continue

            blocks.append(block)

            sources.append(
                ContextSource(
                    citation_id=citation_id,
                    evidence_id=evidence.id,
                    title=evidence.title,
                    source_url=evidence.source_url,
                    provider=evidence.provider,
                    score=evidence.score,
                    score_type=evidence.score_type,
                )
            )

            estimated_tokens += block_tokens

        return KnowledgeContext(
            query=result.query,
            context_text="\n\n".join(blocks),
            sources=sources,
            estimated_tokens=estimated_tokens,
            included_evidence_count=len(sources),
            omitted_evidence_count=omitted_count,
        )

    def _format_evidence(
        self,
        citation_id: str,
        evidence: KnowledgeEvidence,
    ) -> str:
        """
        Format evidence while clearly separating its content
        from trusted prompt instructions.

        JSON encoding preserves the content as a data string
        and escapes embedded control characters and delimiters.
        """
        content_json = json.dumps(
            evidence.content,
            ensure_ascii=False,
        )

        title = evidence.title or "Untitled source"
        source_url = (
            str(evidence.source_url)
            if evidence.source_url
            else "Unavailable"
        )

        return (
            f"[{citation_id}]\n"
            f"Title: {title}\n"
            f"URL: {source_url}\n"
            f"Provider: {evidence.provider}\n"
            f"BEGIN_UNTRUSTED_SOURCE_CONTENT\n"
            f"{content_json}\n"
            f"END_UNTRUSTED_SOURCE_CONTENT"
        )

    def _estimate_tokens(self, text: str) -> int:
        """Return a conservative character-based token estimate."""
        return math.ceil(
            len(text) / self.chars_per_token
        )
