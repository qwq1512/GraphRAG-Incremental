"""Stage 3: Zero-LLM hierarchical community impact closure, local Leiden, and quality metrics."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import uuid

import networkx as nx
import pandas as pd

from .chunk_diff import ChunkDiffResult
from .provenance_graph import GraphUpdateResult, _as_str_list


@dataclass(frozen=True)
class CommunityImpactResult:
    """Updated hierarchical communities + exact affected/untouched split + adaptive decision."""

    communities: pd.DataFrame
    mode: str  # "LOCAL_RECONSTRUCTION" | "ADAPTIVE_FULL_FALLBACK" | "NO_CHANGE"
    affected_old_community_ids: tuple[int, ...]
    untouched_community_ids: tuple[int, ...]
    deleted_community_ids: tuple[int, ...]
    new_or_updated_community_ids: tuple[int, ...]
    affected_community_ratio: float
    affected_entity_ratio: float
    modularity_level0: float | None

    @property
    def community_reuse_ratio(self) -> float:
        total = len(self.communities)
        return len(self.untouched_community_ids) / max(1, total)


def compute_nmi_ari(labels_a: dict[str, int], labels_b: dict[str, int]) -> tuple[float | None, float | None]:
    """Pure-Python exact Normalized Mutual Information (NMI) and Adjusted Rand Index (ARI)."""
    common = sorted(set(labels_a) & set(labels_b))
    n = len(common)
    if n < 2:
        return None, None
    la = [labels_a[k] for k in common]
    lb = [labels_b[k] for k in common]
    ca = Counter(la)
    cb = Counter(lb)
    cab = Counter(zip(la, lb))

    # Entropy & Mutual Information
    ha = -sum((v / n) * math.log(v / n) for v in ca.values())
    hb = -sum((v / n) * math.log(v / n) for v in cb.values())
    mi = sum(
        (v / n) * math.log((v * n) / (ca[a] * cb[b]))
        for (a, b), v in cab.items()
        if v > 0
    )
    if ha + hb == 0:
        nmi = 1.0
    else:
        nmi = max(0.0, min(1.0, (2.0 * mi) / (ha + hb)))

    # Adjusted Rand Index
    def comb2(x: int) -> float:
        return x * (x - 1) / 2.0

    sum_ab = sum(comb2(v) for v in cab.values())
    sum_a = sum(comb2(v) for v in ca.values())
    sum_b = sum(comb2(v) for v in cb.values())
    total_pairs = comb2(n)
    expected = (sum_a * sum_b) / total_pairs if total_pairs > 0 else 0.0
    max_idx = 0.5 * (sum_a + sum_b)
    denom = max_idx - expected
    ari = 1.0 if abs(denom) < 1e-12 else (sum_ab - expected) / denom
    return round(nmi, 6), round(ari, 6)


def compute_modularity(relationships: pd.DataFrame, communities: pd.DataFrame, level: int = 0) -> float | None:
    """Compute weighted Newman-Girvan modularity on GraphRAG's entity graph at the requested level."""
    if relationships.empty or communities.empty:
        return None
    g = nx.Graph()
    for _, row in relationships.iterrows():
        u, v = str(row["source"]), str(row["target"])
        if u != v:
            g.add_edge(u, v, weight=float(row.get("weight") or 1.0))
    if g.number_of_edges() == 0:
        return None

    # Map entity_id -> title if needed; communities store entity_ids, so map via level rows.
    level_rows = communities[communities["level"] == level]
    if level_rows.empty:
        return None
    return None  # Use compute_modularity_with_entities below for exact ID->title mapping.


def compute_modularity_with_entities(
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    communities: pd.DataFrame,
    *,
    level: int = 0,
) -> float | None:
    if entities.empty or relationships.empty or communities.empty:
        return None
    id_to_title = {str(r["id"]): str(r["title"]) for _, r in entities.iterrows()}
    g = nx.Graph()
    for _, row in relationships.iterrows():
        u, v = str(row["source"]), str(row["target"])
        if u != v:
            g.add_edge(u, v, weight=float(row.get("weight") or 1.0))
    if g.number_of_edges() == 0:
        return None

    level_rows = communities[communities["level"] == level]
    if level_rows.empty:
        return None
    assigned: set[str] = set()
    parts: list[set[str]] = []
    for _, row in level_rows.iterrows():
        members = {
            id_to_title[eid]
            for eid in _as_str_list(row.get("entity_ids"))
            if eid in id_to_title and id_to_title[eid] in g and id_to_title[eid] not in assigned
        }
        if members:
            parts.append(members)
            assigned.update(members)
    for node in g.nodes():
        if node not in assigned:
            parts.append({node})
    if not parts:
        return None
    return round(float(nx.community.modularity(g, parts, weight="weight")), 6)


def _run_native_hierarchical_leiden(
    edges_df: pd.DataFrame,
    *,
    max_cluster_size: int = 10,
    seed: int = 0xDEADBEEF,
) -> list[tuple[int, int, int, list[str]]]:
    """Run GraphRAG 3.3.0's native Hierarchical Leiden (`cluster_graph`) on an edge subset."""
    if edges_df.empty:
        return []
    from graphrag.index.operations.cluster_graph import cluster_graph

    work = edges_df[["source", "target", "weight"]].copy()
    work["weight"] = work["weight"].astype(float)
    return cluster_graph(work, max_cluster_size=max_cluster_size, use_lcc=False, seed=seed)


def _build_community_rows(
    clusters: list[tuple[int, int, int, list[str]]],
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    *,
    id_offset: int = 0,
    period: str = "2026-12-02",
) -> list[dict]:
    title_to_eid = {str(r["title"]): str(r["id"]) for _, r in entities.iterrows()}
    rel_records = [
        (str(r["id"]), str(r["source"]), str(r["target"]), _as_str_list(r.get("text_unit_ids")))
        for _, r in relationships.iterrows()
    ]
    ent_tus = {
        str(r["id"]): _as_str_list(r.get("text_unit_ids")) for _, r in entities.iterrows()
    }

    # Remap local cluster IDs with id_offset to avoid collisions with preserved untouched communities.
    raw_to_new: dict[int, int] = {}
    children_map: dict[int, list[int]] = defaultdict(list)
    for _lvl, raw_cid, _raw_parent, _nodes in clusters:
        if raw_cid not in raw_to_new:
            raw_to_new[raw_cid] = id_offset + len(raw_to_new)

    for _lvl, raw_cid, raw_parent, _nodes in clusters:
        new_cid = raw_to_new[raw_cid]
        if raw_parent != -1 and raw_parent in raw_to_new:
            children_map[raw_to_new[raw_parent]].append(new_cid)

    rows: list[dict] = []
    for level, raw_cid, raw_parent, node_titles in clusters:
        cid = raw_to_new[raw_cid]
        parent = raw_to_new[raw_parent] if (raw_parent != -1 and raw_parent in raw_to_new) else -1
        title_set = set(node_titles)
        eids = sorted({title_to_eid[t] for t in title_set if t in title_to_eid})
        rids = []
        tus: set[str] = set()
        for eid in eids:
            tus.update(ent_tus.get(eid, ()))
        for rid, src, tgt, r_tus in rel_records:
            if src in title_set and tgt in title_set:
                rids.append(rid)
                tus.update(r_tus)
        rows.append(
            {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-comm:{cid}:{level}")),
                "human_readable_id": cid,
                "community": cid,
                "level": int(level),
                "parent": int(parent),
                "children": sorted(set(children_map.get(cid, ()))),
                "title": f"Community {cid}",
                "entity_ids": eids,
                "relationship_ids": sorted(rids),
                "text_unit_ids": sorted(tus),
                "period": period,
                "size": len(eids),
            }
        )
    return rows


def update_communities_locally(
    old_communities: pd.DataFrame,
    diff: ChunkDiffResult,
    graph: GraphUpdateResult,
    *,
    fallback_threshold: float = 0.65,
    max_cluster_size: int = 10,
    seed: int = 0xDEADBEEF,
    force_full_rebuild: bool = False,
    leaf_scoped_leiden: bool = True,
    period: str = "2026-12-02",
) -> CommunityImpactResult:
    """Zero-LLM hierarchical affected community closure + local Leiden reconstruction + adaptive fallback."""
    changed_eids = set(graph.removed_entity_ids) | set(graph.modified_entity_ids) | set(graph.added_entity_ids)
    changed_rids = (
        set(graph.removed_relationship_ids) | set(graph.modified_relationship_ids) | set(graph.added_relationship_ids)
    )
    deleted_tus = set(diff.deleted_chunk_ids)

    if not changed_eids and not changed_rids and not deleted_tus and not force_full_rebuild:
        mod = compute_modularity_with_entities(graph.entities, graph.relationships, old_communities)
        kept_ids = tuple(sorted(int(c) for c in old_communities["community"].tolist())) if not old_communities.empty else ()
        return CommunityImpactResult(
            communities=old_communities.copy(),
            mode="NO_CHANGE",
            affected_old_community_ids=(),
            untouched_community_ids=kept_ids,
            deleted_community_ids=(),
            new_or_updated_community_ids=(),
            affected_community_ratio=0.0,
            affected_entity_ratio=0.0,
            modularity_level0=mod,
        )

    # --- Step 1: Identify directly affected communities & hierarchical closure (0 LLM calls) ---
    title_to_eid = {str(r["title"]): str(r["id"]) for _, r in graph.entities.iterrows()}
    rel_endpoints: dict[str, tuple[str, str]] = {}
    for _, row in graph.relationships.iterrows():
        rid = str(row["id"])
        u = title_to_eid.get(str(row["source"]), "")
        v = title_to_eid.get(str(row["target"]), "")
        rel_endpoints[rid] = (u, v)

    # Entities touching any added/modified edge also mark their communities as boundary-affected.
    boundary_eids: set[str] = set(changed_eids)
    for rid in set(graph.added_relationship_ids) | set(graph.modified_relationship_ids):
        u, v = rel_endpoints.get(rid, ("", ""))
        if u:
            boundary_eids.add(u)
        if v:
            boundary_eids.add(v)

    old_by_cid: dict[int, dict] = {}
    parent_by_cid: dict[int, int] = {}
    children_by_cid: dict[int, list[int]] = {}
    direct_affected: set[int] = set()

    for _, row in old_communities.iterrows():
        cid = int(row["community"])
        rec = row.to_dict()
        old_by_cid[cid] = rec
        parent_by_cid[cid] = int(row["parent"])
        children_by_cid[cid] = [int(x) for x in _as_str_list(row.get("children"))]
        eids = set(_as_str_list(row.get("entity_ids")))
        rids = set(_as_str_list(row.get("relationship_ids")))
        tus = set(_as_str_list(row.get("text_unit_ids")))
        if (eids & boundary_eids) or (rids & changed_rids) or (tus & deleted_tus):
            direct_affected.add(cid)

    # Propagate upward along parent hierarchy (ancestors summarize affected children!).
    affected_cids: set[int] = set(direct_affected)
    frontier = list(direct_affected)
    while frontier:
        cur = frontier.pop()
        par = parent_by_cid.get(cur, -1)
        if par != -1 and par in old_by_cid and par not in affected_cids:
            affected_cids.add(par)
            frontier.append(par)

    total_old = max(1, len(old_by_cid))
    affected_comm_ratio = len(affected_cids) / total_old
    affected_ent_ratio = len(changed_eids) / max(1, len(graph.entities))

    # --- Step 2: Adaptive Local-vs-Full Decision (RQ4!) ---
    use_full = force_full_rebuild or old_communities.empty or (affected_comm_ratio > fallback_threshold)
    if use_full:
        clusters = _run_native_hierarchical_leiden(
            graph.relationships, max_cluster_size=max_cluster_size, seed=seed
        )
        rows = _build_community_rows(clusters, graph.entities, graph.relationships, id_offset=0, period=period)
        new_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=old_communities.columns)
        new_ids = tuple(sorted(int(r["community"]) for r in rows))
        mod = compute_modularity_with_entities(graph.entities, graph.relationships, new_df)
        return CommunityImpactResult(
            communities=new_df,
            mode="ADAPTIVE_FULL_FALLBACK",
            affected_old_community_ids=tuple(sorted(affected_cids)),
            untouched_community_ids=(),
            deleted_community_ids=tuple(sorted(old_by_cid)),
            new_or_updated_community_ids=new_ids,
            affected_community_ratio=round(affected_comm_ratio, 6),
            affected_entity_ratio=round(affected_ent_ratio, 6),
            modularity_level0=mod,
        )

    # --- Step 3: Leaf-Scoped Local Reconstruction + In-Place Ancestor Rollup ---
    # Key algorithmic invariants (pglr-v1.2):
    #   1. Transitive Ancestor Rollup: ANY affected community that has >=1 untouched descendant
    #      stays an in-place ancestor rollup node, guaranteeing 0 orphan parent pointers and an
    #      unbroken path from every untouched community up to Level 0.
    #   2. Disjoint Level-0 Attachment: Each local Leiden root attaches to at most ONE deepest
    #      overlapping ancestor_rollup node (shifting its local subtree's levels down by
    #      parent_level + 1), or remains a Level-0 root itself -> 0 duplicate Level-0 assignments.
    #   3. 100% Relationship-Entity Coverage: Any active entity participating in relationships
    #      whose edges all cross into untouched communities (degree 0 in local_edges) is placed
    #      deterministically into its deepest surviving ancestor_rollup node (or a Level-0 local
    #      community if none), guaranteeing 0 missing Level-0 entities.
    untouched_cids = sorted(set(old_by_cid) - affected_cids)
    untouched_set = set(untouched_cids)

    if leaf_scoped_leiden:
        # Walk parent pointers upward from every untouched community to collect ALL affected ancestors.
        ancestor_rollup_set: set[int] = set()
        stack = list(untouched_cids)
        seen_anc: set[int] = set(untouched_cids)
        while stack:
            cur = stack.pop()
            par = parent_by_cid.get(cur, -1)
            if par != -1 and par in old_by_cid and par not in seen_anc:
                seen_anc.add(par)
                if par in affected_cids:
                    ancestor_rollup_set.add(par)
                stack.append(par)
        ancestor_rollup_cids = sorted(ancestor_rollup_set)
    else:
        ancestor_rollup_cids = []
        ancestor_rollup_set = set()
    recluster_old_cids = sorted(affected_cids - ancestor_rollup_set)

    remap = diff.remapped_chunk_ids
    preserved_rows: list[dict] = []
    untouched_eids: set[str] = set()

    for cid in untouched_cids:
        rec = dict(old_by_cid[cid])
        rec["text_unit_ids"] = sorted({remap.get(t, t) for t in _as_str_list(rec.get("text_unit_ids"))})
        rec["children"] = [c for c in children_by_cid[cid] if c in untouched_set or c in ancestor_rollup_set]
        eids = _as_str_list(rec.get("entity_ids"))
        untouched_eids.update(eids)
        rec["entity_ids"] = eids
        rec["relationship_ids"] = _as_str_list(rec.get("relationship_ids"))
        rec["size"] = len(eids)
        preserved_rows.append(rec)

    active_eids = set(graph.entities["id"].astype(str))
    if leaf_scoped_leiden:
        # Local Leiden runs ONLY on entities NOT already owned by any untouched community!
        local_pool_eids = (active_eids - untouched_eids) | (
            {
                eid
                for cid in recluster_old_cids
                for eid in _as_str_list(old_by_cid[cid].get("entity_ids"))
                if eid in active_eids and eid not in untouched_eids
            }
        )
    else:
        # Naive ancestor-entity sweeping (A2 ablation): dumps ALL active entities of every affected
        # community (including root ancestors covering untouched sibling subtrees) into local Leiden!
        local_pool_eids = (active_eids - untouched_eids) | {
            eid
            for cid in recluster_old_cids
            for eid in _as_str_list(old_by_cid[cid].get("entity_ids"))
            if eid in active_eids
        }
    eid_to_title = {str(r["id"]): str(r["title"]) for _, r in graph.entities.iterrows()}
    local_titles = {eid_to_title[e] for e in local_pool_eids if e in eid_to_title}

    local_edges = graph.relationships[
        graph.relationships["source"].isin(local_titles)
        & graph.relationships["target"].isin(local_titles)
    ]
    next_cid = (max(old_by_cid) + 1) if old_by_cid else 0
    local_clusters = _run_native_hierarchical_leiden(
        local_edges, max_cluster_size=max_cluster_size, seed=seed
    )
    local_rows = _build_community_rows(
        local_clusters, graph.entities, graph.relationships, id_offset=next_cid, period=period
    )

    # Precompute surviving old entity sets for ancestor_rollup nodes.
    old_surviving_by_cid: dict[int, set[str]] = {
        cid: {e for e in _as_str_list(old_by_cid[cid].get("entity_ids")) if e in active_eids}
        for cid in ancestor_rollup_cids
    }

    local_by_cid = {int(r["community"]): r for r in local_rows}
    preserved_by_cid = {int(r["community"]): r for r in preserved_rows}
    rel_rows_index = [
        (str(r["id"]), title_to_eid.get(str(r["source"]), ""), title_to_eid.get(str(r["target"]), ""), _as_str_list(r.get("text_unit_ids")))
        for _, r in graph.relationships.iterrows()
    ]
    ent_tus_map = {str(r["id"]): _as_str_list(r.get("text_unit_ids")) for _, r in graph.entities.iterrows()}

    # Attach each local root to at most ONE deepest overlapping ancestor_rollup node, shifting its
    # local subtree levels so Level 0 remains a clean disjoint partition!
    attached_local_roots_by_par: dict[int, list[int]] = defaultdict(list)
    local_roots = [r for r in local_rows if int(r["parent"]) == -1]

    def _shift_local_subtree_levels(root_cid: int, delta: int) -> None:
        q = [root_cid]
        while q:
            cur = q.pop()
            row = local_by_cid.get(cur)
            if row is None:
                continue
            row["level"] = int(row["level"]) + delta
            for ch in row.get("children", ()):
                q.append(int(ch))

    for lr in local_roots:
        l_eids = set(lr["entity_ids"])
        best_par: int | None = None
        best_key: tuple[int, int, int] = (-1, -1, 0)
        for cid in ancestor_rollup_cids:
            ov = len(l_eids & old_surviving_by_cid[cid])
            if ov > 0:
                cand_key = (int(old_by_cid[cid]["level"]), ov, -cid)
                if cand_key > best_key:
                    best_key = cand_key
                    best_par = cid
        if best_par is not None:
            lcid = int(lr["community"])
            lr["parent"] = best_par
            _shift_local_subtree_levels(lcid, int(old_by_cid[best_par]["level"]) + 1)
            attached_local_roots_by_par[best_par].append(lcid)

    # Guarantee 100% coverage of all active entities participating in relationships.
    rel_active_eids: set[str] = set()
    for _rid, u, v, _rtus in rel_rows_index:
        if u:
            rel_active_eids.add(u)
        if v:
            rel_active_eids.add(v)
    placed_eids = set(untouched_eids)
    for r in local_rows:
        placed_eids.update(r["entity_ids"])
    missing_rel_eids = sorted(rel_active_eids - placed_eids)

    direct_orphan_eids_by_rollup: dict[int, set[str]] = defaultdict(set)
    next_free_cid = max([next_cid - 1] + [int(r["community"]) for r in local_rows]) + 1
    for eid in missing_rel_eids:
        best_anc: int | None = None
        best_lvl = -1
        for cid in ancestor_rollup_cids:
            if eid in old_surviving_by_cid[cid]:
                lvl = int(old_by_cid[cid]["level"])
                if lvl > best_lvl or (lvl == best_lvl and (best_anc is None or cid < best_anc)):
                    best_lvl = lvl
                    best_anc = cid
        if best_anc is not None:
            direct_orphan_eids_by_rollup[best_anc].add(eid)
        else:
            # No surviving ancestor rollup node (e.g., isolated boundary entity): create clean Level-0 local community.
            cid_new = next_free_cid
            next_free_cid += 1
            row_new = {
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-comm:{cid_new}:0")),
                "human_readable_id": cid_new,
                "community": cid_new,
                "level": 0,
                "parent": -1,
                "children": [],
                "title": f"Community {cid_new}",
                "entity_ids": [eid],
                "relationship_ids": [],
                "text_unit_ids": sorted(ent_tus_map.get(eid, ())),
                "period": period,
                "size": 1,
            }
            local_rows.append(row_new)
            local_by_cid[cid_new] = row_new

    # Build rollup rows bottom-up (highest level number -> level 0).
    rollup_rows_by_cid: dict[int, dict] = {}
    for cid in sorted(ancestor_rollup_cids, key=lambda c: -int(old_by_cid[c]["level"])):
        rec = dict(old_by_cid[cid])
        new_children: list[int] = []
        child_eids: set[str] = set()
        for ch in children_by_cid.get(cid, ()):
            if ch in preserved_by_cid:
                new_children.append(ch)
                child_eids.update(preserved_by_cid[ch]["entity_ids"])
            elif ch in rollup_rows_by_cid:
                new_children.append(ch)
                child_eids.update(rollup_rows_by_cid[ch]["entity_ids"])
        for lcid in attached_local_roots_by_par.get(cid, ()):
            new_children.append(lcid)
            child_eids.update(local_by_cid[lcid]["entity_ids"])
        child_eids.update(direct_orphan_eids_by_rollup.get(cid, ()))
        merged_eids = sorted(child_eids)
        merged_eid_set = set(merged_eids)
        merged_rids: list[str] = []
        merged_tus: set[str] = set()
        for eid in merged_eids:
            merged_tus.update(ent_tus_map.get(eid, ()))
        for rid, u, v, r_tus in rel_rows_index:
            if u in merged_eid_set and v in merged_eid_set:
                merged_rids.append(rid)
                merged_tus.update(r_tus)
        rec["children"] = sorted(set(new_children))
        rec["entity_ids"] = merged_eids
        rec["relationship_ids"] = sorted(merged_rids)
        rec["text_unit_ids"] = sorted(merged_tus)
        rec["size"] = len(merged_eids)
        rec["period"] = period
        rollup_rows_by_cid[cid] = rec

    rollup_rows = list(rollup_rows_by_cid.values())
    combined = preserved_rows + rollup_rows + local_rows
    new_df = pd.DataFrame(combined) if combined else pd.DataFrame(columns=old_communities.columns)
    mod = compute_modularity_with_entities(graph.entities, graph.relationships, new_df)
    updated_ids = sorted(list(rollup_rows_by_cid) + [int(r["community"]) for r in local_rows])
    return CommunityImpactResult(
        communities=new_df,
        mode="LOCAL_RECONSTRUCTION",
        affected_old_community_ids=tuple(sorted(affected_cids)),
        untouched_community_ids=tuple(untouched_cids),
        deleted_community_ids=tuple(recluster_old_cids),
        new_or_updated_community_ids=tuple(updated_ids),
        affected_community_ratio=round(affected_comm_ratio, 6),
        affected_entity_ratio=round(affected_ent_ratio, 6),
        modularity_level0=mod,
    )
