"""Stage 2: Provenance-aware entity/relationship revocation, shared preservation, and incremental merge."""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import uuid
from typing import Callable, Iterable

import pandas as pd

from .chunk_diff import ChunkDiffResult


def _parse_chunk_descriptions(value) -> dict[str, str]:
    """Decode optional per-chunk description provenance map stored as JSON string or dict."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return {}
    if isinstance(value, dict):
        return {str(k): str(v) for k, v in value.items() if str(k) and str(v).strip()}
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return {}
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return {str(k): str(v) for k, v in obj.items() if str(k) and str(v).strip()}
        except ValueError:
            return {}
    return {}


def _compose_from_chunk_descriptions(chunk_descs: dict[str, str], ordered_tids: Iterable[str]) -> str:
    """Deterministically compose a deduplicated description strictly from surviving chunk descriptions."""
    parts: list[str] = []
    for tid in ordered_tids:
        d = chunk_descs.get(tid, "").strip()
        if d:
            parts.append(d)
    for tid, d in chunk_descs.items():
        if d and d.strip():
            parts.append(d.strip())
    return "\n".join(dict.fromkeys(parts))


def _as_str_list(value) -> list[str]:
    if value is None:
        return []
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, str):
        return [value] if value else []
    return [str(x) for x in value if str(x)]


def _norm_title(title: str) -> str:
    return " ".join(str(title).strip().upper().split())


@dataclass(frozen=True)
class ExtractedEntity:
    title: str
    type: str
    description: str
    text_unit_id: str


@dataclass(frozen=True)
class ExtractedRelationship:
    source: str
    target: str
    description: str
    weight: float
    text_unit_id: str


@dataclass(frozen=True)
class ChunkExtractionOutput:
    entities: tuple[ExtractedEntity, ...]
    relationships: tuple[ExtractedRelationship, ...]
    input_tokens: int = 0
    output_tokens: int = 0
    llm_calls: int = 0


# Callable takes (text_unit_id, chunk_text) -> ChunkExtractionOutput
ChunkExtractor = Callable[[str, str], ChunkExtractionOutput]

# Optional callable takes (kind, key_label, existing_desc, new_descs, remaining_chunk_texts) -> (summary, in_tok, out_tok, calls)
DescriptionSummarizer = Callable[
    [str, str, str, list[str], list[str]], tuple[str, int, int, int]
]


@dataclass(frozen=True)
class GraphUpdateResult:
    """Updated GraphRAG entities, relationships, and text_units with exact provenance delta."""

    entities: pd.DataFrame
    relationships: pd.DataFrame
    text_units: pd.DataFrame
    removed_entity_ids: tuple[str, ...]
    removed_entity_titles: tuple[str, ...]
    preserved_shared_entity_ids: tuple[str, ...]
    modified_entity_ids: tuple[str, ...]
    added_entity_ids: tuple[str, ...]
    removed_relationship_ids: tuple[str, ...]
    preserved_shared_relationship_ids: tuple[str, ...]
    modified_relationship_ids: tuple[str, ...]
    added_relationship_ids: tuple[str, ...]
    extraction_calls: int
    extraction_input_tokens: int
    extraction_output_tokens: int
    summarization_calls: int
    summarization_input_tokens: int
    summarization_output_tokens: int

    @property
    def untouched_entity_count(self) -> int:
        changed = set(self.modified_entity_ids) | set(self.added_entity_ids)
        return max(0, len(self.entities) - len(changed))

    @property
    def entity_reuse_ratio(self) -> float:
        return self.untouched_entity_count / max(1, len(self.entities))


def _default_concat_summarizer(
    _kind: str,
    _label: str,
    existing_desc: str,
    new_descs: list[str],
    _remaining_texts: list[str],
) -> tuple[str, int, int, int]:
    """Zero-LLM deterministic fallback merger when no LLM re-summarizer is supplied."""
    parts = [p.strip() for p in [existing_desc, *new_descs] if p and p.strip()]
    unique_parts = list(dict.fromkeys(parts))
    return "\n".join(unique_parts), 0, 0, 0


def update_provenance_graph(
    old_entities: pd.DataFrame,
    old_relationships: pd.DataFrame,
    diff: ChunkDiffResult,
    extractor: ChunkExtractor,
    *,
    summarizer: DescriptionSummarizer | None = None,
    force_reextract_all_chunks: bool = False,
    max_workers: int = 1,
) -> GraphUpdateResult:
    """Execute exact chunk-level provenance revocation + incremental extraction & merge.

    Guarantees:
      1. 0.0% stale residual: any entity/relationship whose supporting text_unit_ids all belong to
         `diff.deleted_chunk_ids` is removed from the active graph.
      2. 100.0% shared retention: any entity/relationship with >=1 surviving text_unit_id stays active.
      3. Minimal LLM calls: ONLY `diff.added_chunk_ids` are sent to `extractor`; ONLY entities/edges
         whose supporting chunk set shrank or gained new descriptions invoke `summarizer`.
    """
    summarizer = summarizer or _default_concat_summarizer
    deleted_set = set(diff.deleted_chunk_ids)
    remap = diff.remapped_chunk_ids
    tu_text_by_id = {
        str(row["id"]): str(row["text"]) for _, row in diff.new_text_units.iterrows()
    }

    # --- Step 1: Revoke deleted chunks from existing entities (0 LLM calls) ---
    active_entities: dict[str, dict] = {}  # norm_title -> entity dict
    removed_entity_ids: list[str] = []
    removed_entity_titles: list[str] = []
    preserved_shared_entity_ids: list[str] = []
    shrunk_entity_keys: set[str] = set()
    max_old_ent_hrid = -1

    for _, row in old_entities.iterrows():
        eid = str(row["id"])
        raw_hrid = row.get("human_readable_id")
        old_hrid = int(raw_hrid) if raw_hrid is not None and not pd.isna(raw_hrid) else None
        if old_hrid is not None and old_hrid > max_old_ent_hrid:
            max_old_ent_hrid = old_hrid
        title = str(row["title"])
        norm = _norm_title(title)
        orig_tus = _as_str_list(row.get("text_unit_ids"))
        raw_chunk_descs = _parse_chunk_descriptions(row.get("chunk_descriptions"))
        mapped_tus: list[str] = []
        mapped_chunk_descs: dict[str, str] = {}
        had_deleted = False
        for tid in orig_tus:
            if tid in deleted_set:
                had_deleted = True
                continue
            new_tid = remap.get(tid, tid)
            mapped_tus.append(new_tid)
            if tid in raw_chunk_descs:
                mapped_chunk_descs[new_tid] = raw_chunk_descs[tid]
        mapped_tus = list(dict.fromkeys(mapped_tus))

        if not mapped_tus:
            removed_entity_ids.append(eid)
            removed_entity_titles.append(title)
            continue

        if had_deleted:
            preserved_shared_entity_ids.append(eid)
            shrunk_entity_keys.add(norm)

        active_entities[norm] = {
            "id": eid,
            "human_readable_id": old_hrid,
            "title": title,
            "type": str(row.get("type") or ""),
            "description": str(row.get("description") or ""),
            "chunk_descriptions": mapped_chunk_descs,
            "has_chunk_desc_provenance": bool(raw_chunk_descs),
            "text_unit_ids": mapped_tus,
            "new_descriptions": [],
            "changed": had_deleted,
            "is_new": False,
        }

    # --- Step 2: Revoke deleted chunks from existing relationships (0 LLM calls) ---
    active_rels: dict[tuple[str, str], dict] = {}  # (norm_src, norm_tgt) -> rel dict
    removed_rel_ids: list[str] = []
    preserved_shared_rel_ids: list[str] = []
    shrunk_rel_keys: set[tuple[str, str]] = set()
    max_old_rel_hrid = -1

    for _, row in old_relationships.iterrows():
        rid = str(row["id"])
        raw_hrid = row.get("human_readable_id")
        old_hrid = int(raw_hrid) if raw_hrid is not None and not pd.isna(raw_hrid) else None
        if old_hrid is not None and old_hrid > max_old_rel_hrid:
            max_old_rel_hrid = old_hrid
        src, tgt = str(row["source"]), str(row["target"])
        nsrc, ntgt = _norm_title(src), _norm_title(tgt)
        orig_tus = _as_str_list(row.get("text_unit_ids"))
        raw_chunk_descs = _parse_chunk_descriptions(row.get("chunk_descriptions"))
        mapped_tus = []
        mapped_chunk_descs: dict[str, str] = {}
        had_deleted = False
        for tid in orig_tus:
            if tid in deleted_set:
                had_deleted = True
                continue
            new_tid = remap.get(tid, tid)
            mapped_tus.append(new_tid)
            if tid in raw_chunk_descs:
                mapped_chunk_descs[new_tid] = raw_chunk_descs[tid]
        mapped_tus = list(dict.fromkeys(mapped_tus))

        if not mapped_tus or nsrc not in active_entities or ntgt not in active_entities:
            removed_rel_ids.append(rid)
            continue

        if had_deleted:
            preserved_shared_rel_ids.append(rid)
            shrunk_rel_keys.add((nsrc, ntgt))

        active_rels[(nsrc, ntgt)] = {
            "id": rid,
            "human_readable_id": old_hrid,
            "source": active_entities[nsrc]["title"],
            "target": active_entities[ntgt]["title"],
            "description": str(row.get("description") or ""),
            "chunk_descriptions": mapped_chunk_descs,
            "has_chunk_desc_provenance": bool(raw_chunk_descs),
            "weight": float(row.get("weight") or 1.0),
            "text_unit_ids": mapped_tus,
            "new_descriptions": [],
            "changed": had_deleted,
            "is_new": False,
        }

    # --- Step 3: Extract ONLY from genuinely added_chunk_ids (or all chunks under A1 ablation) ---
    ext_calls = ext_in = ext_out = 0
    added_ids = list(diff.added_chunk_ids)
    added_set = set(added_ids)
    extra_reextract_ids = (
        [tid for tid in sorted(tu_text_by_id) if tid not in added_set]
        if force_reextract_all_chunks
        else []
    )
    all_extract_ids = added_ids + extra_reextract_ids

    extracted_by_tid: dict[str, ChunkExtractionOutput] = {}
    if max_workers > 1 and len(all_extract_ids) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = {tid: pool.submit(extractor, tid, tu_text_by_id[tid]) for tid in all_extract_ids}
            for tid in all_extract_ids:
                extracted_by_tid[tid] = futures[tid].result()
    else:
        for tid in all_extract_ids:
            extracted_by_tid[tid] = extractor(tid, tu_text_by_id[tid])

    for tid in extra_reextract_ids:
        out = extracted_by_tid[tid]
        ext_calls += out.llm_calls
        ext_in += out.input_tokens
        ext_out += out.output_tokens

    for tid in added_ids:
        out = extracted_by_tid[tid]
        ext_calls += out.llm_calls
        ext_in += out.input_tokens
        ext_out += out.output_tokens

        for ent in out.entities:
            norm = _norm_title(ent.title)
            if not norm:
                continue
            desc_clean = ent.description.strip()
            if norm in active_entities:
                rec = active_entities[norm]
                if tid not in rec["text_unit_ids"]:
                    rec["text_unit_ids"].append(tid)
                if desc_clean:
                    rec["new_descriptions"].append(desc_clean)
                    prev_cd = rec["chunk_descriptions"].get(tid, "")
                    rec["chunk_descriptions"][tid] = (
                        "\n".join(dict.fromkeys([p for p in (prev_cd, desc_clean) if p])) if prev_cd else desc_clean
                    )
                if not rec["type"] and ent.type:
                    rec["type"] = ent.type
                rec["changed"] = True
            else:
                active_entities[norm] = {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-entity:{norm}")),
                    "human_readable_id": None,
                    "title": ent.title.strip(),
                    "type": ent.type.strip(),
                    "description": desc_clean,
                    "chunk_descriptions": ({tid: desc_clean} if desc_clean else {}),
                    "has_chunk_desc_provenance": True,
                    "text_unit_ids": [tid],
                    "new_descriptions": [],
                    "changed": True,
                    "is_new": True,
                }

        for rel in out.relationships:
            nsrc, ntgt = _norm_title(rel.source), _norm_title(rel.target)
            if not nsrc or not ntgt or nsrc == ntgt:
                continue
            # Ensure endpoints exist in active_entities.
            for norm_end, raw_end in ((nsrc, rel.source), (ntgt, rel.target)):
                if norm_end not in active_entities:
                    active_entities[norm_end] = {
                        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-entity:{norm_end}")),
                        "human_readable_id": None,
                        "title": raw_end.strip(),
                        "type": "",
                        "description": "",
                        "chunk_descriptions": {},
                        "has_chunk_desc_provenance": True,
                        "text_unit_ids": [tid],
                        "new_descriptions": [],
                        "changed": True,
                        "is_new": True,
                    }
            key = (nsrc, ntgt)
            rdesc_clean = rel.description.strip()
            if key in active_rels:
                rec = active_rels[key]
                if tid not in rec["text_unit_ids"]:
                    rec["text_unit_ids"].append(tid)
                rec["weight"] = float(rec["weight"]) + float(rel.weight)
                if rdesc_clean:
                    rec["new_descriptions"].append(rdesc_clean)
                    prev_cd = rec["chunk_descriptions"].get(tid, "")
                    rec["chunk_descriptions"][tid] = (
                        "\n".join(dict.fromkeys([p for p in (prev_cd, rdesc_clean) if p])) if prev_cd else rdesc_clean
                    )
                rec["changed"] = True
            else:
                active_rels[key] = {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-rel:{nsrc}->{ntgt}")),
                    "human_readable_id": None,
                    "source": active_entities[nsrc]["title"],
                    "target": active_entities[ntgt]["title"],
                    "description": rdesc_clean,
                    "chunk_descriptions": ({tid: rdesc_clean} if rdesc_clean else {}),
                    "has_chunk_desc_provenance": True,
                    "weight": float(rel.weight),
                    "text_unit_ids": [tid],
                    "new_descriptions": [],
                    "changed": True,
                    "is_new": True,
                }

    # --- Step 4: Selective description composition / re-summarization ---
    # Key invariant:
    #   1. Even newly added entities appearing in >=2 added chunks merge ALL chunks' descriptions.
    #   2. Shrunk shared entities with per-chunk description provenance deterministically drop deleted
    #      chunks' descriptions with 0 LLM calls (eliminating cross-document stale parameter leakage!).
    #   3. Legacy tables without per-chunk provenance invoke `summarizer` for shrunk shared entities.
    sum_calls = sum_in = sum_out = 0
    modified_entity_ids: list[str] = []
    added_entity_ids: list[str] = []
    for norm, rec in active_entities.items():
        if rec["is_new"]:
            added_entity_ids.append(rec["id"])
            if rec["chunk_descriptions"]:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif rec["new_descriptions"]:
                desc, i_tok, o_tok, calls = summarizer(
                    "entity", rec["title"], rec["description"], rec["new_descriptions"], []
                )
                rec["description"] = desc
                sum_in += i_tok
                sum_out += o_tok
                sum_calls += calls
        elif rec["changed"]:
            modified_entity_ids.append(rec["id"])
            if norm in shrunk_entity_keys and rec["has_chunk_desc_provenance"]:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif rec["has_chunk_desc_provenance"] and rec["new_descriptions"] and summarizer is _default_concat_summarizer:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif norm in shrunk_entity_keys or rec["new_descriptions"]:
                rem_texts = [tu_text_by_id[t] for t in rec["text_unit_ids"] if t in tu_text_by_id]
                base_desc = "" if (norm in shrunk_entity_keys and summarizer is not _default_concat_summarizer) else rec["description"]
                desc, i_tok, o_tok, calls = summarizer(
                    "entity", rec["title"], base_desc, rec["new_descriptions"], rem_texts
                )
                rec["description"] = desc
                sum_in += i_tok
                sum_out += o_tok
                sum_calls += calls

    modified_rel_ids: list[str] = []
    added_rel_ids: list[str] = []
    for key, rec in active_rels.items():
        if rec["is_new"]:
            added_rel_ids.append(rec["id"])
            if rec["chunk_descriptions"]:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif rec["new_descriptions"]:
                desc, i_tok, o_tok, calls = summarizer(
                    "relationship",
                    f"{rec['source']} -> {rec['target']}",
                    rec["description"],
                    rec["new_descriptions"],
                    [],
                )
                rec["description"] = desc
                sum_in += i_tok
                sum_out += o_tok
                sum_calls += calls
        elif rec["changed"]:
            modified_rel_ids.append(rec["id"])
            if key in shrunk_rel_keys and rec["has_chunk_desc_provenance"]:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif rec["has_chunk_desc_provenance"] and rec["new_descriptions"] and summarizer is _default_concat_summarizer:
                rec["description"] = _compose_from_chunk_descriptions(rec["chunk_descriptions"], rec["text_unit_ids"])
            elif key in shrunk_rel_keys or rec["new_descriptions"]:
                rem_texts = [tu_text_by_id[t] for t in rec["text_unit_ids"] if t in tu_text_by_id]
                base_desc = "" if (key in shrunk_rel_keys and summarizer is not _default_concat_summarizer) else rec["description"]
                desc, i_tok, o_tok, calls = summarizer(
                    "relationship",
                    f"{rec['source']} -> {rec['target']}",
                    base_desc,
                    rec["new_descriptions"],
                    rem_texts,
                )
                rec["description"] = desc
                sum_in += i_tok
                sum_out += o_tok
                sum_calls += calls

    # --- Step 5: Recompute degrees & preserve monotonic human_readable_id (0 citation drift!) ---
    degree_by_norm: dict[str, int] = defaultdict(int)
    for nsrc, ntgt in active_rels:
        degree_by_norm[nsrc] += 1
        degree_by_norm[ntgt] += 1

    tu_to_entities: dict[str, list[str]] = defaultdict(list)
    tu_to_rels: dict[str, list[str]] = defaultdict(list)

    next_ent_hrid = max_old_ent_hrid + 1
    ent_rows: list[dict] = []
    for norm, rec in sorted(active_entities.items(), key=lambda x: x[1]["title"]):
        if rec["human_readable_id"] is None:
            hrid = next_ent_hrid
            next_ent_hrid += 1
        else:
            hrid = int(rec["human_readable_id"])
        for tid in rec["text_unit_ids"]:
            tu_to_entities[tid].append(rec["id"])
        ent_rows.append(
            {
                "id": rec["id"],
                "human_readable_id": hrid,
                "title": rec["title"],
                "type": rec["type"],
                "description": rec["description"],
                "chunk_descriptions": json.dumps(rec["chunk_descriptions"], ensure_ascii=False, sort_keys=True),
                "text_unit_ids": list(rec["text_unit_ids"]),
                "frequency": len(rec["text_unit_ids"]),
                "degree": degree_by_norm.get(norm, 0),
            }
        )
    ent_rows.sort(key=lambda r: int(r["human_readable_id"]))

    next_rel_hrid = max_old_rel_hrid + 1
    rel_rows: list[dict] = []
    for (nsrc, ntgt), rec in sorted(active_rels.items(), key=lambda x: (x[1]["source"], x[1]["target"])):
        if rec["human_readable_id"] is None:
            hrid = next_rel_hrid
            next_rel_hrid += 1
        else:
            hrid = int(rec["human_readable_id"])
        for tid in rec["text_unit_ids"]:
            tu_to_rels[tid].append(rec["id"])
        rel_rows.append(
            {
                "id": rec["id"],
                "human_readable_id": hrid,
                "source": rec["source"],
                "target": rec["target"],
                "description": rec["description"],
                "chunk_descriptions": json.dumps(rec["chunk_descriptions"], ensure_ascii=False, sort_keys=True),
                "weight": float(rec["weight"]),
                "combined_degree": degree_by_norm.get(nsrc, 0) + degree_by_norm.get(ntgt, 0),
                "text_unit_ids": list(rec["text_unit_ids"]),
            }
        )
    rel_rows.sort(key=lambda r: int(r["human_readable_id"]))

    updated_tus = diff.new_text_units.copy()
    updated_tus["entity_ids"] = [tu_to_entities.get(str(tid), []) for tid in updated_tus["id"]]
    updated_tus["relationship_ids"] = [tu_to_rels.get(str(tid), []) for tid in updated_tus["id"]]

    return GraphUpdateResult(
        entities=pd.DataFrame(ent_rows),
        relationships=pd.DataFrame(rel_rows),
        text_units=updated_tus,
        removed_entity_ids=tuple(sorted(removed_entity_ids)),
        removed_entity_titles=tuple(sorted(removed_entity_titles)),
        preserved_shared_entity_ids=tuple(sorted(preserved_shared_entity_ids)),
        modified_entity_ids=tuple(sorted(modified_entity_ids)),
        added_entity_ids=tuple(sorted(added_entity_ids)),
        removed_relationship_ids=tuple(sorted(removed_rel_ids)),
        preserved_shared_relationship_ids=tuple(sorted(preserved_shared_rel_ids)),
        modified_relationship_ids=tuple(sorted(modified_rel_ids)),
        added_relationship_ids=tuple(sorted(added_rel_ids)),
        extraction_calls=ext_calls,
        extraction_input_tokens=ext_in,
        extraction_output_tokens=ext_out,
        summarization_calls=sum_calls,
        summarization_input_tokens=sum_in,
        summarization_output_tokens=sum_out,
    )
