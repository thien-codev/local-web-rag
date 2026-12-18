from app.knowledge.interfaces.answer_generator import AnswerGenerator
from app.knowledge.schemas.answer import (
    AnswerRequest,
    GeneratedAnswer,
)
from app.knowledge.schemas.knowledge import KnowledgeRequest
from app.knowledge.services.context_builder import ContextBuilder
from app.knowledge.services.hybrid_knowledge_orchestrator import (
    HybridKnowledgeOrchestrator,
)


class HybridAnswerService:
    """
    Coordinate hybrid knowledge retrieval and grounded answer generation.
    """

    def __init__(
        self,
        orchestrator: HybridKnowledgeOrchestrator,
        context_builder: ContextBuilder,
        answer_generator: AnswerGenerator,
    ) -> None:
        self._orchestrator = orchestrator
        self._context_builder = context_builder
        self._answer_generator = answer_generator

    async def answer(
        self,
        request: KnowledgeRequest,
    ) -> GeneratedAnswer:
        # 1. Retrieve and merge local + online evidence.
        knowledge_result = await self._orchestrator.retrieve(request)

        # 2. Build bounded context with citation references.
        context = self._context_builder.build(knowledge_result)

        # 3. Generate an answer using the prepared context.
        answer_request = AnswerRequest(
            query=request.query,
            context=context,
        )

        return await self._answer_generator.generate(answer_request)
