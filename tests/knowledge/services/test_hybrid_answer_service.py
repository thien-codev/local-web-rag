import pytest

from app.knowledge.schemas.answer import (
    AnswerRequest,
    GeneratedAnswer,
)
from app.knowledge.schemas.knowledge import (
    ContextSource,
    KnowledgeEvidence,
    KnowledgeRequest,
    KnowledgeResult,
)
from app.knowledge.services.context_builder import ContextBuilder
from app.knowledge.services.hybrid_answer_service import (
    HybridAnswerService,
)


class FakeOrchestrator:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received_request = None

    async def retrieve(self, request):
        self.received_request = request

        if self.error:
            raise self.error

        return self.result


class FakeAnswerGenerator:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.received_request = None

    async def generate(self, request: AnswerRequest):
        self.received_request = request

        if self.error:
            raise self.error

        return self.result


def make_knowledge_result():
    return KnowledgeResult(
        query="What are Python lists?",
        provider="hybrid",
        evidence=[
            KnowledgeEvidence(
                id="evidence-001",
                title="Python Data Structures",
                content="Lists are mutable sequences in Python.",
                source_url=(
                    "https://docs.python.org/3/tutorial/datastructures.html"
                ),
                provider="local_chroma",
            )
        ],
    )


def make_generated_answer():
    return GeneratedAnswer(
        query="What are Python lists?",
        answer="Python lists are mutable sequences [S1].",
        citations=[
            ContextSource(
                citation_id="S1",
                evidence_id="evidence-001",
                title="Python Data Structures",
                source_url=(
                    "https://docs.python.org/3/tutorial/datastructures.html"
                ),
                provider="local_chroma",
            )
        ],
        provider="ollama",
        model="qwen3.5:9b",
        prompt_tokens=100,
        completion_tokens=20,
    )


@pytest.mark.asyncio
async def test_answer_retrieves_builds_context_and_generates_answer():
    knowledge_result = make_knowledge_result()
    generated_answer = make_generated_answer()

    orchestrator = FakeOrchestrator(result=knowledge_result)
    generator = FakeAnswerGenerator(result=generated_answer)

    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=ContextBuilder(),
        answer_generator=generator,
    )

    request = KnowledgeRequest(
        query="What are Python lists?",
        max_results=5,
    )

    result = await service.answer(request)

    assert result == generated_answer

    # Verify retrieval received the original request.
    assert orchestrator.received_request == request

    # Verify the answer generator received the correct query.
    assert generator.received_request.query == request.query

    # Verify context contains the retrieved evidence.
    context = generator.received_request.context

    assert context.included_evidence_count == 1
    assert len(context.sources) == 1
    assert context.sources[0].citation_id == "S1"
    assert context.sources[0].evidence_id == "evidence-001"
    assert "Lists are mutable sequences" in context.context_text


@pytest.mark.asyncio
async def test_answer_with_no_evidence_still_generates_answer():
    knowledge_result = KnowledgeResult(
        query="Unknown question",
        provider="hybrid",
        evidence=[],
    )

    orchestrator = FakeOrchestrator(result=knowledge_result)
    generator = FakeAnswerGenerator(
        result=GeneratedAnswer(
            query="Unknown question",
            answer="I don't have enough evidence to answer this.",
            citations=[],
            provider="ollama",
            model="qwen3.5:9b",
        )
    )

    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=ContextBuilder(),
        answer_generator=generator,
    )

    result = await service.answer(
        KnowledgeRequest(query="Unknown question")
    )

    assert result.citations == []
    assert generator.received_request.context.included_evidence_count == 0
    assert generator.received_request.context.context_text == ""


@pytest.mark.asyncio
async def test_answer_propagates_retrieval_error():
    orchestrator = FakeOrchestrator(
        error=RuntimeError("Retrieval failed")
    )
    generator = FakeAnswerGenerator()

    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=ContextBuilder(),
        answer_generator=generator,
    )

    with pytest.raises(RuntimeError, match="Retrieval failed"):
        await service.answer(
            KnowledgeRequest(query="Test query")
        )

    # Generation must not happen if retrieval fails.
    assert generator.received_request is None


@pytest.mark.asyncio
async def test_answer_propagates_generation_error():
    orchestrator = FakeOrchestrator(
        result=make_knowledge_result()
    )
    generator = FakeAnswerGenerator(
        error=RuntimeError("Generation failed")
    )

    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=ContextBuilder(),
        answer_generator=generator,
    )

    with pytest.raises(RuntimeError, match="Generation failed"):
        await service.answer(
            KnowledgeRequest(query="What are Python lists?")
        )


@pytest.mark.asyncio
async def test_answer_preserves_original_query():
    query = "How do Python lists work?"

    knowledge_result = KnowledgeResult(
        query=query,
        provider="hybrid",
        evidence=[],
    )

    orchestrator = FakeOrchestrator(result=knowledge_result)
    generator = FakeAnswerGenerator(
        result=GeneratedAnswer(
            query=query,
            answer="A list is a mutable sequence.",
            citations=[],
            provider="ollama",
            model="qwen3.5:9b",
        )
    )

    service = HybridAnswerService(
        orchestrator=orchestrator,
        context_builder=ContextBuilder(),
        answer_generator=generator,
    )

    result = await service.answer(
        KnowledgeRequest(query=query)
    )

    assert result.query == query
    assert generator.received_request.query == query
