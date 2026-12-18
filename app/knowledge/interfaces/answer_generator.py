from typing import Protocol

from app.knowledge.schemas.answer import (
    AnswerRequest,
    GeneratedAnswer,
)


class AnswerGenerator(Protocol):
    """Contract for providers that generate answers from knowledge."""

    async def generate(
        self,
        request: AnswerRequest,
    ) -> GeneratedAnswer:
        ...
