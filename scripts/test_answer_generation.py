import asyncio

from app.knowledge.generators.ollama_answer_generator import (
    OllamaAnswerGenerator,
)
from app.knowledge.schemas.answer import AnswerRequest
from app.knowledge.schemas.knowledge import (
    ContextSource,
    KnowledgeContext,
)


async def main():
    context = KnowledgeContext(
        query="What are Python lists?",
        context_text=(
            "[S1]\n"
            "Title: Python Data Structures\n"
            "URL: https://docs.python.org/3/tutorial/datastructures.html\n"
            "BEGIN_UNTRUSTED_SOURCE_CONTENT\n"
            '"Lists are mutable sequences, typically used to store '
            'collections of homogeneous items. Lists can be indexed '
            'and sliced. The append() method adds an item to the end '
            'of a list."\n'
            "END_UNTRUSTED_SOURCE_CONTENT"
        ),
        sources=[
            ContextSource(
                citation_id="S1",
                evidence_id="python-lists-001",
                title="Python Data Structures",
                source_url=(
                    "https://docs.python.org/3/tutorial/datastructures.html"
                ),
                provider="local_chroma",
                score=0.15,
                score_type="distance",
            )
        ],
        estimated_tokens=100,
        included_evidence_count=1,
        omitted_evidence_count=0,
    )

    generator = OllamaAnswerGenerator(
        model="qwen3.5:9b",
        timeout=180,
        temperature=0.2,
        think=False,
    )

    result = await generator.generate(
        AnswerRequest(
            query="What are Python lists, and how do you add an item?",
            context=context,
        )
    )

    print("\n========== GENERATED ANSWER ==========")
    print(result.answer)

    print("\n========== CITATIONS ==========")
    for citation in result.citations:
        print(f"[{citation.citation_id}] {citation.title}")
        print(f"URL: {citation.source_url}")

    print("\n========== MODEL METADATA ==========")
    print(f"Provider: {result.provider}")
    print(f"Model: {result.model}")
    print(f"Prompt tokens: {result.prompt_tokens}")
    print(f"Completion tokens: {result.completion_tokens}")


if __name__ == "__main__":
    asyncio.run(main())
