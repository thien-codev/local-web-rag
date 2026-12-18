from pydantic import BaseModel


class IngestionResult(BaseModel):
    document_id: str
    title: str
    chunks_count: int
    content_hash: str