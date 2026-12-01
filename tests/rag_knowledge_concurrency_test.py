# -*- coding: utf-8 -*-
"""Regression tests for per-document write serialization in KnowledgeBase."""
import asyncio
from unittest.async_case import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock

from agentscope.embedding import EmbeddingModelBase, EmbeddingResponse
from agentscope.message import TextBlock
from agentscope.rag import Chunk, KnowledgeBase
from agentscope.rag._vdb import (
    DocumentSummary,
    VectorRecord,
    VectorSearchResult,
    VectorStoreBase,
)


class _FakeStore(VectorStoreBase):
    """In-memory store with upsert-by-(document_id, chunk_index)."""

    def __init__(self) -> None:
        """Start with an empty collection."""
        self.records: dict[tuple[str, int], VectorRecord] = {}
        self.created = False

    async def create_collection(self, name: str, dimensions: int) -> None:
        """Mark the collection as created."""
        self.created = True

    async def delete_collection(self, name: str) -> None:
        """Drop all records."""
        self.records.clear()
        self.created = False

    async def has_collection(self, name: str) -> bool:
        """Return whether the collection exists."""
        return self.created

    async def insert(
        self,
        collection: str,
        records: list[VectorRecord],
    ) -> None:
        """Upsert records one by one, yielding between them."""
        for record in records:
            await asyncio.sleep(0)
            self.records[
                (record.document_id, record.chunk.chunk_index)
            ] = record

    async def delete(
        self,
        collection: str,
        document_id: str,
        metadata_filter: dict | None = None,
    ) -> None:
        """Delete every record of one document."""
        for key in [key for key in self.records if key[0] == document_id]:
            del self.records[key]

    async def search(
        self,
        collection: str,
        query_vector: list[float],
        top_k: int = 5,
        metadata_filter: dict | None = None,
    ) -> list[VectorSearchResult]:
        """Search is unused by these tests."""
        return []

    async def list_documents(
        self,
        collection: str,
        metadata_filter: dict | None = None,
    ) -> list[DocumentSummary]:
        """List documents is unused by these tests."""
        return []

    async def list_chunks(
        self,
        collection: str,
        document_id: str,
        *,
        offset: int = 0,
        limit: int = 30,
        metadata_filter: dict | None = None,
    ) -> list[Chunk]:
        """Return one document's chunks in chunk_index order."""
        chunks = [
            record.chunk
            for (doc_id, _), record in sorted(self.records.items())
            if doc_id == document_id
        ]
        return chunks[offset : offset + limit]


def _chunks(version: str, count: int) -> list[Chunk]:
    """Build chunks whose text identifies their version."""
    return [
        Chunk(
            content=TextBlock(text=f"{version}-chunk-{i}"),
            source="doc.txt",
            chunk_index=i,
            total_chunks=count,
        )
        for i in range(count)
    ]


class KnowledgeConcurrencyTest(IsolatedAsyncioTestCase):
    """Concurrent writes to the same document must be linearised."""

    def setUp(self) -> None:
        """Bind a knowledge base to the fake store."""
        self.store = _FakeStore()
        self.embedding = AsyncMock(spec=EmbeddingModelBase)
        self.embedding.dimensions = 3
        self.embedding.supports_multimodal = False
        self.knowledge = KnowledgeBase(
            name="documents",
            description="Test documents",
            embedding_model=self.embedding,
            vector_store=self.store,
            collection="documents",
        )

    async def test_concurrent_inserts_do_not_mix_versions(self) -> None:
        """Two concurrent inserts of one document leave exactly one
        version stored, never chunks mixed from both."""
        # No barrier here: with the fix the two inserts are
        # serialised, so a barrier inside the embedding call would
        # deadlock. Interleaving is forced by the fake store, which
        # yields between records.
        self.embedding.side_effect = lambda inputs: EmbeddingResponse(
            embeddings=[[1.0, 0.0, 0.0] for _ in inputs],
        )
        await asyncio.wait_for(
            asyncio.gather(
                self.knowledge.insert_document(
                    _chunks("A", 3),
                    document_id="doc1",
                ),
                self.knowledge.insert_document(
                    _chunks("B", 2),
                    document_id="doc1",
                ),
            ),
            timeout=5,
        )
        stored = await self.knowledge.list_chunks("doc1")
        texts = [chunk.content.text for chunk in stored]
        self.assertIn(
            texts,
            [
                ["A-chunk-0", "A-chunk-1", "A-chunk-2"],
                ["B-chunk-0", "B-chunk-1"],
            ],
        )

    async def test_delete_during_insert_is_not_undone(self) -> None:
        """A delete issued while an insert is in flight removes the
        document instead of being undone by the landing chunks."""

        async def slow_embed(inputs: list) -> EmbeddingResponse:
            """Hold the insert at the embedding boundary."""
            await asyncio.sleep(0.2)
            return EmbeddingResponse(
                embeddings=[[1.0, 0.0, 0.0] for _ in inputs],
            )

        self.embedding.side_effect = slow_embed
        insert = asyncio.create_task(
            self.knowledge.insert_document(
                _chunks("A", 2),
                document_id="doc1",
            ),
        )
        await asyncio.sleep(0.05)
        await self.knowledge.delete_document("doc1")
        await insert
        stored = await self.knowledge.list_chunks("doc1")
        self.assertEqual(stored, [])
