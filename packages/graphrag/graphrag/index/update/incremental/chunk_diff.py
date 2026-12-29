"""Stage 1: Content-hash chunk diff and zero-LLM chunk reuse/remapping for GraphRAG."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Callable, Iterable, Mapping

import pandas as pd


def normalize_chunk_text(text: str) -> str:
    """Normalize line endings and outer whitespace for stable chunk hashing."""
    return re.sub(r"\r\n?", "\n", text).strip()


def content_hash(text: str) -> str:
    return hashlib.sha256(normalize_chunk_text(text).encode("utf-8")).hexdigest()


def stable_id(*parts: str) -> str:
    joined = "\x1f".join(parts)
    return hashlib.sha512(joined.encode("utf-8")).hexdigest()


def default_chunk_text(
    text: str,
    *,
    chunk_size: int = 1200,
    chunk_overlap: int = 100,
    encoding_name: str = "o200k_base",
) -> list[tuple[str, int]]:
    """Chunk document text with tiktoken (matching GraphRAG 3.3.0's o200k_base 1200/100 config)."""
    try:
        import tiktoken

        enc = tiktoken.get_encoding(encoding_name)
        tokens = enc.encode(text)
        if not tokens:
            return []
        step = max(1, chunk_size - chunk_overlap)
        out: list[tuple[str, int]] = []
        for start in range(0, len(tokens), step):
            slice_toks = tokens[start : start + chunk_size]
            out.append((enc.decode(slice_toks), len(slice_toks)))
            if start + chunk_size >= len(tokens):
                break
        return out
    except Exception:
        # Fallback character-window chunker for offline environments without tiktoken cache.
        if not text.strip():
            return []
        step = max(1, chunk_size - chunk_overlap)
        return [
            (text[i : i + chunk_size], min(chunk_size, len(text) - i))
            for i in range(0, len(text), step)
        ]


@dataclass(frozen=True)
class ChunkDiffResult:
    """Exact chunk-level delta between the old active index and the updated document corpus."""

    new_documents: pd.DataFrame
    new_text_units: pd.DataFrame
    unchanged_chunk_ids: tuple[str, ...]
    remapped_chunk_ids: dict[str, str]  # old_chunk_id -> new_chunk_id (same content hash!)
    deleted_chunk_ids: tuple[str, ...]
    added_chunk_ids: tuple[str, ...]
    retired_document_titles: tuple[str, ...]
    added_document_titles: tuple[str, ...]
    modified_document_titles: tuple[str, ...]
    unchanged_document_titles: tuple[str, ...]

    @property
    def total_new_chunks(self) -> int:
        return len(self.new_text_units)

    @property
    def reused_chunk_count(self) -> int:
        return len(self.unchanged_chunk_ids) + len(self.remapped_chunk_ids)

    @property
    def chunk_reuse_ratio(self) -> float:
        return self.reused_chunk_count / max(1, self.total_new_chunks)


def compute_chunk_diff(
    old_documents: pd.DataFrame,
    old_text_units: pd.DataFrame,
    new_corpus: Mapping[str, str],
    *,
    chunker: Callable[[str], list[tuple[str, int]]] | None = None,
    creation_date: str = "2026-12-02 00:00:00 +0800",
) -> ChunkDiffResult:
    """Compare old GraphRAG documents/text_units with a new document corpus at exact chunk hash level.

    - Unchanged documents keep their exact existing document IDs and chunk IDs (0 LLM calls).
    - Modified/replacement documents re-chunk and reuse any chunk whose normalized SHA-256 matches
      an existing chunk from the old index (remapping provenance old_chunk_id -> new_chunk_id with 0 LLM calls).
    - Only genuinely new/modified chunk content enters `added_chunk_ids` for LLM extraction.
    - Old chunks no longer referenced (neither unchanged nor remapped) enter `deleted_chunk_ids` for revocation.
    """
    chunker = chunker or default_chunk_text
    old_doc_by_title = {
        str(row["title"]): row for _, row in old_documents.iterrows()
    }
    old_doc_by_id = {
        str(row["id"]): row for _, row in old_documents.iterrows()
    }
    old_tu_by_doc: dict[str, list[dict]] = {}
    old_tu_by_hash: dict[str, list[str]] = {}
    all_old_tu_ids: set[str] = set()

    for _, row in old_text_units.iterrows():
        tid = str(row["id"])
        did = str(row["document_id"])
        all_old_tu_ids.add(tid)
        old_tu_by_doc.setdefault(did, []).append(row.to_dict())
        h = content_hash(str(row["text"]))
        old_tu_by_hash.setdefault(h, []).append(tid)

    old_titles = set(old_doc_by_title)
    new_titles = set(new_corpus)
    retired_titles = sorted(old_titles - new_titles)
    added_titles = sorted(new_titles - old_titles)

    unchanged_titles: list[str] = []
    modified_titles: list[str] = []
    unchanged_chunk_ids: list[str] = []
    remapped_chunk_ids: dict[str, str] = {}
    added_chunk_ids: list[str] = []

    doc_rows: list[dict] = []
    tu_rows: list[dict] = []
    tu_hrid = 0
    used_old_for_remap: set[str] = set()

    for doc_idx, title in enumerate(sorted(new_corpus)):
        text = new_corpus[title]
        if title in old_doc_by_title and content_hash(str(old_doc_by_title[title]["text"])) == content_hash(text):
            # Exact unchanged document: preserve original document_id and all text_unit_ids!
            old_doc = old_doc_by_title[title]
            did = str(old_doc["id"])
            existing_tus = old_tu_by_doc.get(did, [])
            unchanged_titles.append(title)
            kept_ids = []
            for tu in existing_tus:
                tid = str(tu["id"])
                kept_ids.append(tid)
                unchanged_chunk_ids.append(tid)
                used_old_for_remap.add(tid)
                tu_rows.append(
                    {
                        "id": tid,
                        "human_readable_id": tu_hrid,
                        "text": str(tu["text"]),
                        "n_tokens": int(tu["n_tokens"]),
                        "document_id": did,
                        "entity_ids": list(tu["entity_ids"]) if tu.get("entity_ids") is not None else [],
                        "relationship_ids": list(tu["relationship_ids"]) if tu.get("relationship_ids") is not None else [],
                        "covariate_ids": [],
                    }
                )
                tu_hrid += 1
            doc_rows.append(
                {
                    "id": did,
                    "human_readable_id": doc_idx,
                    "title": title,
                    "text": str(old_doc["text"]),
                    "text_unit_ids": kept_ids,
                    "creation_date": str(old_doc.get("creation_date") or creation_date),
                    "raw_data": None,
                }
            )
            continue

        if title in old_doc_by_title:
            modified_titles.append(title)

        did = stable_id("doc", title, content_hash(text))
        chunks = chunker(text)
        doc_chunk_ids: list[str] = []
        for chunk_idx, (chunk_str, n_tok) in enumerate(chunks):
            ch = content_hash(chunk_str)
            new_tid = stable_id("tu", did, str(chunk_idx), ch)
            doc_chunk_ids.append(new_tid)
            # Check if an identical chunk hash existed in the old index (e.g., unchanged clause in replacement doc!).
            match_old = next(
                (oid for oid in old_tu_by_hash.get(ch, ()) if oid not in used_old_for_remap),
                None,
            )
            if match_old is not None:
                remapped_chunk_ids[match_old] = new_tid
                used_old_for_remap.add(match_old)
            else:
                added_chunk_ids.append(new_tid)
            tu_rows.append(
                {
                    "id": new_tid,
                    "human_readable_id": tu_hrid,
                    "text": chunk_str,
                    "n_tokens": int(n_tok),
                    "document_id": did,
                    "entity_ids": [],
                    "relationship_ids": [],
                    "covariate_ids": [],
                }
            )
            tu_hrid += 1

        doc_rows.append(
            {
                "id": did,
                "human_readable_id": doc_idx,
                "title": title,
                "text": text,
                "text_unit_ids": doc_chunk_ids,
                "creation_date": creation_date,
                "raw_data": None,
            }
        )

    survived_old = set(unchanged_chunk_ids) | set(remapped_chunk_ids.keys())
    deleted_chunk_ids = tuple(sorted(all_old_tu_ids - survived_old))

    new_documents = pd.DataFrame(doc_rows)
    new_text_units = pd.DataFrame(tu_rows)
    return ChunkDiffResult(
        new_documents=new_documents,
        new_text_units=new_text_units,
        unchanged_chunk_ids=tuple(sorted(unchanged_chunk_ids)),
        remapped_chunk_ids=remapped_chunk_ids,
        deleted_chunk_ids=deleted_chunk_ids,
        added_chunk_ids=tuple(sorted(added_chunk_ids)),
        retired_document_titles=tuple(retired_titles),
        added_document_titles=tuple(added_titles),
        modified_document_titles=tuple(sorted(modified_titles)),
        unchanged_document_titles=tuple(sorted(unchanged_titles)),
    )
