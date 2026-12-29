"""Incremental document replacement for complete GraphRAG corpus snapshots."""

from graphrag.index.update.incremental.model_result import ModelResult
from graphrag.index.update.incremental.pipeline import (
    empty_graphrag_tables,
    load_graphrag_tables,
    run_pglr_update,
)
from graphrag.index.update.incremental.provenance_graph import (
    ChunkExtractionOutput,
    ExtractedEntity,
    ExtractedRelationship,
)

__all__ = [
    "ChunkExtractionOutput",
    "ExtractedEntity",
    "ExtractedRelationship",
    "ModelResult",
    "empty_graphrag_tables",
    "load_graphrag_tables",
    "run_pglr_update",
]
