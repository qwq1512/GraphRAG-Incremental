"""Stage 5: End-to-end PGLR whole-index GraphRAG local reconstruction & vector sync."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from typing import Callable, Mapping

import pandas as pd

from . import PGLR_VERSION
from .chunk_diff import ChunkDiffResult, compute_chunk_diff
from .community_impact import (
    CommunityImpactResult,
    compute_nmi_ari,
    update_communities_locally,
)
from .provenance_graph import (
    ChunkExtractor,
    DescriptionSummarizer,
    GraphUpdateResult,
    _as_str_list,
    update_provenance_graph,
)
from .report_updater import (
    ReportGeneratorLLM,
    ReportUpdateResult,
    audit_reused_report_citations,
    update_community_reports_selectively,
)


@dataclass(frozen=True)
class PGLRAblationConfig:
    """Controlled single-factor ablation switches for thesis ablation experiments (A1–A4)."""

    disable_chunk_reuse: bool = False             # A1: w/o Content-Hash Chunk Reuse
    disable_leaf_scoped_leiden: bool = False      # A2: w/o Leaf-Scoped Local Leiden (v1.0 ancestor sweep)
    disable_selective_report_reuse: bool = False  # A3: w/o Selective Report Reuse (regenerate all reports)
    disable_adaptive_fallback: bool = False       # A4: w/o Adaptive Full-Rebuild Fallback


def empty_graphrag_tables() -> dict[str, pd.DataFrame]:
    """Return empty GraphRAG-compatible tables for clean from-scratch initial/full builds."""
    return {
        "documents": pd.DataFrame(columns=["id", "human_readable_id", "title", "text", "text_unit_ids", "creation_date", "raw_data"]),
        "text_units": pd.DataFrame(columns=["id", "human_readable_id", "text", "n_tokens", "document_id", "entity_ids", "relationship_ids", "covariate_ids"]),
        "entities": pd.DataFrame(columns=["id", "human_readable_id", "title", "type", "description", "chunk_descriptions", "text_unit_ids", "frequency", "degree"]),
        "relationships": pd.DataFrame(columns=["id", "human_readable_id", "source", "target", "description", "chunk_descriptions", "weight", "combined_degree", "text_unit_ids"]),
        "communities": pd.DataFrame(columns=["id", "human_readable_id", "community", "level", "parent", "children", "title", "entity_ids", "relationship_ids", "text_unit_ids", "period", "size"]),
        "community_reports": pd.DataFrame(columns=["id", "human_readable_id", "community", "level", "parent", "children", "title", "summary", "full_content", "rank", "rating_explanation", "findings", "full_content_json", "period", "size"]),
    }


@dataclass(frozen=True)
class VectorSyncPlan:
    """Exact incremental vector index sync plan guaranteeing 0 missing and 0 orphan vectors."""

    text_units_to_delete: tuple[str, ...]
    text_units_to_embed: tuple[str, ...]
    text_units_reused: int
    entities_to_delete: tuple[str, ...]
    entities_to_embed: tuple[str, ...]
    entities_reused: int
    reports_to_delete: tuple[str, ...]
    reports_to_embed: tuple[str, ...]
    reports_reused: int
    missing_after_sync: int
    orphan_after_sync: int

    @property
    def total_reembed_items(self) -> int:
        return len(self.text_units_to_embed) + len(self.entities_to_embed) + len(self.reports_to_embed)

    @property
    def total_reused_items(self) -> int:
        return self.text_units_reused + self.entities_reused + self.reports_reused

    @property
    def vector_reuse_ratio(self) -> float:
        denom = self.total_reembed_items + self.total_reused_items
        return self.total_reused_items / max(1, denom)


def compute_vector_sync(
    old_text_units: pd.DataFrame,
    old_entities: pd.DataFrame,
    old_reports: pd.DataFrame,
    diff: ChunkDiffResult,
    graph: GraphUpdateResult,
    reports: ReportUpdateResult,
) -> VectorSyncPlan:
    """Compute exact incremental delete + embed sets across all 3 GraphRAG vector tables."""
    # 1. Text units
    tu_del = diff.deleted_chunk_ids
    tu_emb = diff.added_chunk_ids
    tu_reused = len(diff.unchanged_chunk_ids) + len(diff.remapped_chunk_ids)

    # 2. Entities
    ent_del = graph.removed_entity_ids
    ent_emb = tuple(sorted(set(graph.added_entity_ids) | set(graph.modified_entity_ids)))
    ent_reused = max(0, len(graph.entities) - len(ent_emb))

    # 3. Community reports
    old_rep_by_cid = (
        {int(r["community"]): str(r["id"]) for _, r in old_reports.iterrows()}
        if not old_reports.empty
        else {}
    )
    new_rep_by_cid = (
        {int(r["community"]): str(r["id"]) for _, r in reports.community_reports.iterrows()}
        if not reports.community_reports.empty
        else {}
    )
    rep_del = tuple(sorted(old_rep_by_cid[c] for c in reports.deleted_report_communities if c in old_rep_by_cid))
    rep_emb = tuple(sorted(new_rep_by_cid[c] for c in reports.regenerated_report_communities if c in new_rep_by_cid))
    rep_reused = len(reports.reused_report_communities)

    # Simulate post-sync active vector key sets and verify 0 missing & 0 orphan!
    old_tu_ids = set(old_text_units["id"].astype(str)) if not old_text_units.empty else set()
    remap = diff.remapped_chunk_ids
    synced_tu = {remap.get(x, x) for x in (old_tu_ids - set(tu_del))} | set(tu_emb)
    target_tu = set(graph.text_units["id"].astype(str)) if not graph.text_units.empty else set()

    old_ent_ids = set(old_entities["id"].astype(str)) if not old_entities.empty else set()
    synced_ent = (old_ent_ids - set(ent_del)) | set(ent_emb)
    target_ent = set(graph.entities["id"].astype(str)) if not graph.entities.empty else set()

    old_rep_ids = set(old_reports["id"].astype(str)) if not old_reports.empty else set()
    synced_rep = (old_rep_ids - set(rep_del)) | set(rep_emb)
    target_rep = set(reports.community_reports["id"].astype(str)) if not reports.community_reports.empty else set()

    missing = len(target_tu - synced_tu) + len(target_ent - synced_ent) + len(target_rep - synced_rep)
    orphan = len(synced_tu - target_tu) + len(synced_ent - target_ent) + len(synced_rep - target_rep)

    return VectorSyncPlan(
        text_units_to_delete=tu_del,
        text_units_to_embed=tu_emb,
        text_units_reused=tu_reused,
        entities_to_delete=ent_del,
        entities_to_embed=ent_emb,
        entities_reused=ent_reused,
        reports_to_delete=rep_del,
        reports_to_embed=rep_emb,
        reports_reused=rep_reused,
        missing_after_sync=missing,
        orphan_after_sync=orphan,
    )


def evaluate_correctness(
    old_entities: pd.DataFrame,
    old_relationships: pd.DataFrame,
    diff: ChunkDiffResult,
    graph: GraphUpdateResult,
    community_result: CommunityImpactResult,
    reports: ReportUpdateResult,
    vector_sync: VectorSyncPlan,
    *,
    reference_full_communities: pd.DataFrame | None = None,
    reference_full_entities: pd.DataFrame | None = None,
) -> dict:
    """Compute thesis-grade correctness, locality, structural, and cost metrics."""
    deleted_set = set(diff.deleted_chunk_ids)

    # 1. Stale residual rates (retired chunks remaining anywhere in active tables -> MUST be 0.0!).
    active_tu_ids = set(graph.text_units["id"].astype(str)) if not graph.text_units.empty else set()
    stale_chunks = len(active_tu_ids & deleted_set)
    stale_ent_refs = sum(
        1
        for _, r in graph.entities.iterrows()
        if set(_as_str_list(r.get("text_unit_ids"))) & deleted_set
    )
    stale_rel_refs = sum(
        1
        for _, r in graph.relationships.iterrows()
        if set(_as_str_list(r.get("text_unit_ids"))) & deleted_set
    )

    # 2. Shared/surviving knowledge retention rates (entities/rels with >=1 surviving chunk -> MUST be 100.0%!).
    surviving_old_ent = 0
    retained_old_ent = 0
    active_ent_ids = set(graph.entities["id"].astype(str)) if not graph.entities.empty else set()
    for _, r in old_entities.iterrows():
        rem = set(_as_str_list(r.get("text_unit_ids"))) - deleted_set
        if rem:
            surviving_old_ent += 1
            if str(r["id"]) in active_ent_ids:
                retained_old_ent += 1

    surviving_old_rel = 0
    retained_old_rel = 0
    active_rel_ids = set(graph.relationships["id"].astype(str)) if not graph.relationships.empty else set()
    for _, r in old_relationships.iterrows():
        rem = set(_as_str_list(r.get("text_unit_ids"))) - deleted_set
        if rem:
            surviving_old_rel += 1
            if str(r["id"]) in active_rel_ids:
                retained_old_rel += 1

    # 3. Structural community coverage, hierarchy integrity, and reused-report citation audit (pglr-v1.2).
    citation_audit = audit_reused_report_citations(
        old_entities,
        old_relationships,
        graph.entities,
        graph.relationships,
        reports.community_reports,
        reports.reused_report_communities,
    )
    title_to_eid = (
        {str(r["title"]): str(r["id"]) for _, r in graph.entities.iterrows()}
        if not graph.entities.empty
        else {}
    )
    rel_active_eids: set[str] = set()
    if not graph.relationships.empty:
        for _, r in graph.relationships.iterrows():
            u = title_to_eid.get(str(r["source"]), "")
            v = title_to_eid.get(str(r["target"]), "")
            if u:
                rel_active_eids.add(u)
            if v:
                rel_active_eids.add(v)
    comms_df = community_result.communities
    lvl0_counts: dict[str, int] = {}
    all_comm_eids: set[str] = set()
    orphan_parent_count = 0
    if not comms_df.empty:
        all_cids = set(int(c) for c in comms_df["community"].tolist())
        for _, r in comms_df.iterrows():
            par = int(r["parent"])
            if par != -1 and par not in all_cids:
                orphan_parent_count += 1
            eids_list = _as_str_list(r.get("entity_ids"))
            all_comm_eids.update(eids_list)
            if int(r["level"]) == 0:
                for eid in eids_list:
                    lvl0_counts[eid] = lvl0_counts.get(eid, 0) + 1
    lvl0_eids = set(lvl0_counts)
    rel_missing_lvl0 = len(rel_active_eids - lvl0_eids)
    rel_missing_any = len(rel_active_eids - all_comm_eids)
    lvl0_dup_count = sum(1 for c in lvl0_counts.values() if c > 1)
    lvl0_cov_ratio = round((len(rel_active_eids) - rel_missing_lvl0) / max(1, len(rel_active_eids)), 6)

    # 4. Optional NMI/ARI against Full Rebuild partition at level 0 (plus explicit common/union coverage).
    nmi = ari = None
    nmi_common_count = nmi_union_count = None
    if reference_full_communities is not None and reference_full_entities is not None:
        id_to_t_local = {str(r["id"]): str(r["title"]).upper() for _, r in graph.entities.iterrows()}
        id_to_t_full = {str(r["id"]): str(r["title"]).upper() for _, r in reference_full_entities.iterrows()}
        lbl_local = {
            id_to_t_local[eid]: int(r["community"])
            for _, r in comms_df[comms_df["level"] == 0].iterrows()
            for eid in _as_str_list(r.get("entity_ids"))
            if eid in id_to_t_local
        }
        lbl_full = {
            id_to_t_full[eid]: int(r["community"])
            for _, r in reference_full_communities[reference_full_communities["level"] == 0].iterrows()
            for eid in _as_str_list(r.get("entity_ids"))
            if eid in id_to_t_full
        }
        nmi_common_count = len(set(lbl_local) & set(lbl_full))
        nmi_union_count = len(set(lbl_local) | set(lbl_full))
        nmi, ari = compute_nmi_ari(lbl_local, lbl_full)

    tot_in = graph.extraction_input_tokens + graph.summarization_input_tokens + reports.report_input_tokens
    tot_out = graph.extraction_output_tokens + graph.summarization_output_tokens + reports.report_output_tokens
    tot_calls = graph.extraction_calls + graph.summarization_calls + reports.report_calls
    tot_all_miss_cny = round((2 * tot_in + 8 * tot_out) / 1_000_000, 9)

    return {
        "pglr_version": PGLR_VERSION,
        "community_mode": community_result.mode,
        "locality": {
            "chunk_reuse_ratio": round(diff.chunk_reuse_ratio, 6),
            "added_chunks": len(diff.added_chunk_ids),
            "deleted_chunks": len(diff.deleted_chunk_ids),
            "reused_chunks": diff.reused_chunk_count,
            "total_new_chunks": diff.total_new_chunks,
            "entity_reuse_ratio": round(graph.entity_reuse_ratio, 6),
            "community_reuse_ratio": round(community_result.community_reuse_ratio, 6),
            "affected_community_ratio": community_result.affected_community_ratio,
            "report_reuse_ratio": round(reports.report_reuse_ratio, 6),
            "reused_reports": len(reports.reused_report_communities),
            "regenerated_reports": len(reports.regenerated_report_communities),
            "deleted_reports": len(reports.deleted_report_communities),
            "vector_reuse_ratio": round(vector_sync.vector_reuse_ratio, 6),
        },
        "correctness": {
            "stale_chunk_residual_count": stale_chunks,
            "stale_entity_provenance_count": stale_ent_refs,
            "stale_relationship_provenance_count": stale_rel_refs,
            "stale_residual_rate": round((stale_chunks + stale_ent_refs + stale_rel_refs) / max(1, len(deleted_set)), 6),
            "shared_entity_retention_rate": round(retained_old_ent / max(1, surviving_old_ent), 6),
            "shared_relationship_retention_rate": round(retained_old_rel / max(1, surviving_old_rel), 6),
            "vector_missing_count": vector_sync.missing_after_sync,
            "vector_orphan_count": vector_sync.orphan_after_sync,
            "failed_report_count": len(reports.failed_report_communities),
            "reused_report_checked_count": citation_audit["checked_reports"],
            "reused_report_citation_mismatch_count": citation_audit["mismatched_reports"],
            "reused_report_checked_refs": citation_audit["checked_refs"],
            "reused_report_mismatched_refs": citation_audit["mismatched_refs"],
            "rel_entity_total_count": len(rel_active_eids),
            "rel_entity_level0_missing_count": rel_missing_lvl0,
            "rel_entity_any_level_missing_count": rel_missing_any,
            "level0_duplicate_entity_count": lvl0_dup_count,
            "orphan_parent_community_count": orphan_parent_count,
            "level0_entity_coverage_ratio": lvl0_cov_ratio,
        },
        "community_quality": {
            "modularity_level0": community_result.modularity_level0,
            "nmi_vs_full": nmi,
            "ari_vs_full": ari,
            "nmi_common_entity_count": nmi_common_count,
            "nmi_union_entity_count": nmi_union_count,
        },
        "cost": {
            "total_llm_calls": tot_calls,
            "total_input_tokens": tot_in,
            "total_output_tokens": tot_out,
            "total_tokens": tot_in + tot_out,
            "total_all_miss_peak_cny": tot_all_miss_cny,
            "extraction": {
                "calls": graph.extraction_calls,
                "input_tokens": graph.extraction_input_tokens,
                "output_tokens": graph.extraction_output_tokens,
            },
            "summarization": {
                "calls": graph.summarization_calls,
                "input_tokens": graph.summarization_input_tokens,
                "output_tokens": graph.summarization_output_tokens,
            },
            "reports": {
                "calls": reports.report_calls,
                "retry_calls": reports.report_retry_calls,
                "input_tokens": reports.report_input_tokens,
                "output_tokens": reports.report_output_tokens,
                "cache_hit_tokens": reports.report_cache_hit_tokens,
                "billed_cny": reports.report_billed_cny,
                "all_miss_peak_cny": reports.report_all_miss_peak_cny,
            },
            "vectors": {
                "reembed_items": vector_sync.total_reembed_items,
                "reused_items": vector_sync.total_reused_items,
            },
        },
    }


def load_graphrag_tables(output_dir: Path) -> dict[str, pd.DataFrame]:
    return {
        name: pd.read_parquet(output_dir / f"{name}.parquet")
        for name in ("documents", "text_units", "entities", "relationships", "communities", "community_reports")
    }


def save_graphrag_tables(
    output_dir: Path,
    *,
    documents: pd.DataFrame,
    text_units: pd.DataFrame,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    communities: pd.DataFrame,
    community_reports: pd.DataFrame,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, df in (
        ("documents", documents),
        ("text_units", text_units),
        ("entities", entities),
        ("relationships", relationships),
        ("communities", communities),
        ("community_reports", community_reports),
    ):
        df.to_parquet(output_dir / f"{name}.parquet", index=False)


def run_pglr_update(
    old_tables: Mapping[str, pd.DataFrame],
    new_corpus: Mapping[str, str],
    *,
    extractor: ChunkExtractor,
    report_llm: ReportGeneratorLLM,
    summarizer: DescriptionSummarizer | None = None,
    chunker: Callable[[str], list[tuple[str, int]]] | None = None,
    fallback_threshold: float = 0.65,
    max_cluster_size: int = 10,
    seed: int = 0xDEADBEEF,
    force_full_rebuild: bool = False,
    ablation: PGLRAblationConfig | None = None,
    max_report_retries: int = 1,
    max_workers: int = 1,
    output_dir: Path | None = None,
    reference_full_tables: Mapping[str, pd.DataFrame] | None = None,
) -> dict:
    """Execute full end-to-end PGLR whole-index GraphRAG local reconstruction."""
    started = perf_counter()
    abl = ablation or PGLRAblationConfig()
    eff_threshold = 1.01 if (abl.disable_adaptive_fallback and not force_full_rebuild) else fallback_threshold

    diff = compute_chunk_diff(
        old_tables["documents"], old_tables["text_units"], new_corpus, chunker=chunker
    )
    graph = update_provenance_graph(
        old_tables["entities"],
        old_tables["relationships"],
        diff,
        extractor,
        summarizer=summarizer,
        force_reextract_all_chunks=abl.disable_chunk_reuse,
        max_workers=max_workers,
    )
    comm = update_communities_locally(
        old_tables["communities"],
        diff,
        graph,
        fallback_threshold=eff_threshold,
        max_cluster_size=max_cluster_size,
        seed=seed,
        force_full_rebuild=force_full_rebuild,
        leaf_scoped_leiden=(not abl.disable_leaf_scoped_leiden),
    )
    reports = update_community_reports_selectively(
        old_tables["community_reports"],
        comm,
        graph,
        report_llm,
        selective_reuse=(not abl.disable_selective_report_reuse),
        max_report_retries=max_report_retries,
        max_workers=max_workers,
    )
    vec = compute_vector_sync(
        old_tables["text_units"],
        old_tables["entities"],
        old_tables["community_reports"],
        diff,
        graph,
        reports,
    )
    if output_dir is not None:
        save_graphrag_tables(
            output_dir,
            documents=diff.new_documents,
            text_units=graph.text_units,
            entities=graph.entities,
            relationships=graph.relationships,
            communities=comm.communities,
            community_reports=reports.community_reports,
        )
    metrics = evaluate_correctness(
        old_tables["entities"],
        old_tables["relationships"],
        diff,
        graph,
        comm,
        reports,
        vec,
        reference_full_communities=(reference_full_tables["communities"] if reference_full_tables else None),
        reference_full_entities=(reference_full_tables["entities"] if reference_full_tables else None),
    )
    metrics["ablation"] = asdict(abl)
    metrics["max_report_retries"] = max_report_retries
    metrics["elapsed_seconds"] = round(perf_counter() - started, 6)
    return {
        "metrics": metrics,
        "tables": {
            "documents": diff.new_documents,
            "text_units": graph.text_units,
            "entities": graph.entities,
            "relationships": graph.relationships,
            "communities": comm.communities,
            "community_reports": reports.community_reports,
        },
        "diff": diff,
        "graph": graph,
        "communities": comm,
        "reports": reports,
        "vector_sync": vec,
    }
