"""Ingestion: turn a repository into searchable, embedded chunks."""

from codebase_rag.ingestion.chunker import TextChunk, chunk_text
from codebase_rag.ingestion.jobs import IngestJobService
from codebase_rag.ingestion.pipeline import IngestionService, IngestStats

__all__ = [
    "IngestJobService",
    "IngestStats",
    "IngestionService",
    "TextChunk",
    "chunk_text",
]
