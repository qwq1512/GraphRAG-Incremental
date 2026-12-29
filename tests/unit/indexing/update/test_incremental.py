"""Synthetic tests for GraphRAG-Incremental."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import pandas as pd

from graphrag.api.incremental import load_graphrag_tables, run_pglr_update
from graphrag.index.update.incremental.community_impact import compute_nmi_ari
from graphrag.index.update.incremental.pipeline import (
    PGLRAblationConfig,
    empty_graphrag_tables,
)
from graphrag.index.update.incremental.provenance_graph import (
    ChunkExtractionOutput,
    ExtractedEntity,
    ExtractedRelationship,
)
from graphrag.index.update.incremental.qa_eval import (
    GraphRAGHybridRetriever,
    build_naive_append_tables,
    compute_objective_pattern_recall,
    tokenize_zh_en,
)
from graphrag.index.update.incremental.model_result import ModelResult

def _mock_report_llm(prompt: str) -> ModelResult:
    payload = json.loads(prompt.rsplit("\n", 1)[-1])
    cid = payload["community_id"]
    resp = {
        "title": f"社区 {cid} 更新报告",
        "summary": f"社区 {cid} 含 {len(payload['entities'])} 个实体与 {len(payload['relationships'])} 条关系。",
        "rating": 6.5,
        "rating_explanation": "局部重构更新完成",
        "findings": [
            {
                "summary": f"核心发现 {cid}",
                "explanation": "依据活动实体与关系生成。[Data: Entities (0); Relationships (0)]",
            }
        ],
    }
    raw = json.dumps(resp, ensure_ascii=False)
    in_tok = max(100, len(prompt) // 3)
    out_tok = max(80, len(raw) // 2)
    return ModelResult(
        model="offline-mock-report",
        prompt=prompt,
        raw_response=raw,
        text=raw,
        usage={
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "cache_hit_tokens": 0,
            "cost_cny": (2 * in_tok + 8 * out_tok) / 1_000_000,
        },
        http_status=200,
        error=None,
        provider_called=True,
    )


def _build_multi_doc_index(num_docs: int = 10):
    """Build a realistic multi-document GraphRAG-format index (10 docs, 10 distinct communities + shared hub)."""
    doc_rows, tu_rows, ent_rows, rel_rows, comm_rows, rep_rows = [], [], [], [], [], []
    # Shared standard hub entity backed by Doc 0 and Doc 1 (to verify 100% shared retention!).
    shared_eid = "ent_shared_hub"
    ent_rows.append(
        {
            "id": shared_eid,
            "human_readable_id": 0,
            "title": "SHARED_BASE_STANDARD",
            "type": "STANDARD",
            "description": "Shared base requirement referenced by Doc 0 and Doc 1.",
            "text_unit_ids": ["tu_0_0", "tu_1_0"],
            "frequency": 2,
            "degree": 2,
        }
    )
    hrid = 1
    rel_hrid = 0

    for d in range(num_docs):
        did = f"doc_{d}"
        tu0, tu1 = f"tu_{d}_0", f"tu_{d}_1"
        txt0 = f"Document {d} Section 1: technical specification A{d} and limit {10 + d}%."
        txt1 = f"Document {d} Section 2: testing method B{d} and procedure P{d}."
        doc_rows.append(
            {
                "id": did,
                "human_readable_id": d,
                "title": f"STD_{d:02d}-2015.txt",
                "text": txt0 + "\n\n" + txt1,
                "text_unit_ids": [tu0, tu1],
                "creation_date": "2026-12-01",
                "raw_data": None,
            }
        )
        e_a, e_b, e_c = f"ent_{d}_a", f"ent_{d}_b", f"ent_{d}_c"
        r_ab, r_bc = f"rel_{d}_ab", f"rel_{d}_bc"
        tu_rows.append(
            {
                "id": tu0,
                "human_readable_id": d * 2,
                "text": txt0,
                "n_tokens": 200,
                "document_id": did,
                "entity_ids": [e_a, e_b] + ([shared_eid] if d in (0, 1) else []),
                "relationship_ids": [r_ab],
                "covariate_ids": [],
            }
        )
        tu_rows.append(
            {
                "id": tu1,
                "human_readable_id": d * 2 + 1,
                "text": txt1,
                "n_tokens": 200,
                "document_id": did,
                "entity_ids": [e_b, e_c],
                "relationship_ids": [r_bc],
                "covariate_ids": [],
            }
        )
        for eid, title, tus in (
            (e_a, f"PARAM_A{d}", [tu0]),
            (e_b, f"DEVICE_B{d}", [tu0, tu1]),
            (e_c, f"METHOD_C{d}", [tu1]),
        ):
            ent_rows.append(
                {
                    "id": eid,
                    "human_readable_id": hrid,
                    "title": title,
                    "type": "CONCEPT",
                    "description": f"Description of {title}",
                    "text_unit_ids": tus,
                    "frequency": len(tus),
                    "degree": 2,
                }
            )
            hrid += 1
        rel_rows.append(
            {
                "id": r_ab,
                "human_readable_id": rel_hrid,
                "source": f"PARAM_A{d}",
                "target": f"DEVICE_B{d}",
                "description": f"PARAM_A{d} applies to DEVICE_B{d}",
                "weight": 5.0,
                "combined_degree": 4,
                "text_unit_ids": [tu0],
            }
        )
        rel_hrid += 1
        rel_rows.append(
            {
                "id": r_bc,
                "human_readable_id": rel_hrid,
                "source": f"DEVICE_B{d}",
                "target": f"METHOD_C{d}",
                "description": f"DEVICE_B{d} tested by METHOD_C{d}",
                "weight": 5.0,
                "combined_degree": 4,
                "text_unit_ids": [tu1],
            }
        )
        rel_hrid += 1
        comm_eids = [e_a, e_b, e_c] + ([shared_eid] if d == 1 else [])
        comm_rows.append(
            {
                "id": f"comm_uuid_{d}",
                "human_readable_id": d,
                "community": d,
                "level": 0,
                "parent": -1,
                "children": [],
                "title": f"Community {d}",
                "entity_ids": comm_eids,
                "relationship_ids": [r_ab, r_bc],
                "text_unit_ids": [tu0, tu1],
                "period": "2026-12-01",
                "size": len(comm_eids),
            }
        )
        rep_rows.append(
            {
                "id": f"rep_uuid_{d}",
                "human_readable_id": d,
                "community": d,
                "level": 0,
                "parent": -1,
                "children": [],
                "title": f"Original Report {d}",
                "summary": f"Summary for Doc {d}",
                "full_content": f"# Original Report {d}\nSummary for Doc {d}",
                "rank": 5.0,
                "rating_explanation": "initial",
                "findings": [{"summary": "F0", "explanation": f"Fact for Doc {d}"}],
                "full_content_json": "{}",
                "period": "2026-12-01",
                "size": len(comm_eids),
            }
        )

    return {
        "documents": pd.DataFrame(doc_rows),
        "text_units": pd.DataFrame(tu_rows),
        "entities": pd.DataFrame(ent_rows),
        "relationships": pd.DataFrame(rel_rows),
        "communities": pd.DataFrame(comm_rows),
        "community_reports": pd.DataFrame(rep_rows),
    }


class PGLRTests(unittest.TestCase):
    def test_exact_nmi_and_ari(self):
        a = {"x1": 0, "x2": 0, "x3": 1, "x4": 1}
        b = {"x1": 5, "x2": 5, "x3": 9, "x4": 9}
        nmi, ari = compute_nmi_ari(a, b)
        self.assertEqual(nmi, 1.0)
        self.assertEqual(ari, 1.0)

    def test_10_doc_single_replacement_achieves_high_token_savings_and_zero_stale(self):
        tables = _build_multi_doc_index(10)
        new_corpus = {str(r["title"]): str(r["text"]) for _, r in tables["documents"].iterrows()}
        # Replace Doc 0 (STD_00-2015.txt) with new version STD_00-2025.txt where Section 2 is unchanged!
        del new_corpus["STD_00-2015.txt"]
        new_corpus["STD_00-2025.txt"] = (
            "Document 0 Section 1 REVISED: technical specification A0_NEW and limit 40%.\n\n"
            "Document 0 Section 2: testing method B0 and procedure P0."
        )

        def split_sections(text: str):
            return [(part, 200) for part in text.split("\n\n") if part.strip()]

        def extractor(tid: str, text: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("PARAM_A0_NEW", "CONCEPT", "Revised limit 40%", tid),
                    ExtractedEntity("DEVICE_B0", "CONCEPT", "Updated device B0", tid),
                ),
                relationships=(
                    ExtractedRelationship("PARAM_A0_NEW", "DEVICE_B0", "revised applies_to", 6.0, tid),
                ),
                input_tokens=1200,
                output_tokens=250,
                llm_calls=1,
            )

        with tempfile.TemporaryDirectory() as tmp:
            local_res = run_pglr_update(
                tables,
                new_corpus,
                extractor=extractor,
                report_llm=_mock_report_llm,
                chunker=split_sections,
                fallback_threshold=0.65,
                output_dir=Path(tmp) / "local_out",
            )
            full_res = run_pglr_update(
                tables,
                new_corpus,
                extractor=extractor,
                report_llm=_mock_report_llm,
                chunker=split_sections,
                force_full_rebuild=True,
            )

        ml = local_res["metrics"]
        mf = full_res["metrics"]

        # Mode MUST be LOCAL_RECONSTRUCTION!
        self.assertEqual(ml["community_mode"], "LOCAL_RECONSTRUCTION")
        # 19/20 chunks reused (18 unchanged + 1 remapped unchanged clause in replacement doc!), ONLY 1 chunk extracted!
        self.assertEqual(ml["locality"]["added_chunks"], 1)
        self.assertEqual(ml["locality"]["reused_chunks"], 19)
        self.assertAlmostEqual(ml["locality"]["chunk_reuse_ratio"], 0.95)
        # 0% stale residual: retired PARAM_A0 is GONE, while SHARED_BASE_STANDARD (still backed by Doc 1) is 100% RETAINED!
        active_titles = set(local_res["tables"]["entities"]["title"])
        self.assertNotIn("PARAM_A0", active_titles)
        self.assertIn("PARAM_A0_NEW", active_titles)
        self.assertIn("SHARED_BASE_STANDARD", active_titles)
        self.assertEqual(ml["correctness"]["stale_residual_rate"], 0.0)
        self.assertEqual(ml["correctness"]["shared_entity_retention_rate"], 1.0)
        self.assertEqual(ml["correctness"]["shared_relationship_retention_rate"], 1.0)
        # 80%+ of community reports reused with 0 LLM calls!
        self.assertGreaterEqual(ml["locality"]["report_reuse_ratio"], 0.80)
        # Vector integrity exact: 0 missing, 0 orphan, high vector reuse!
        self.assertEqual(ml["correctness"]["vector_missing_count"], 0)
        self.assertEqual(ml["correctness"]["vector_orphan_count"], 0)
        self.assertGreaterEqual(ml["locality"]["vector_reuse_ratio"], 0.80)
        # Real Token reduction vs Full Rebuild (even counting only reports + 1 chunk extraction)!
        self.assertLess(ml["cost"]["total_tokens"], mf["cost"]["total_tokens"] * 0.5)

    def test_chunk_and_report_reuse_flags_and_concurrency(self):
        tables = _build_multi_doc_index(10)
        new_corpus = {str(r["title"]): str(r["text"]) for _, r in tables["documents"].iterrows()}
        del new_corpus["STD_00-2015.txt"]
        new_corpus["STD_00-2025.txt"] = (
            "Document 0 Section 1 REVISED: technical specification A0_NEW and limit 40%.\n\n"
            "Document 0 Section 2: testing method B0 and procedure P0."
        )

        def split_sections(text: str):
            return [(part, 200) for part in text.split("\n\n") if part.strip()]

        def extractor(tid: str, text: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("PARAM_A0_NEW", "CONCEPT", "Revised limit 40%", tid),
                    ExtractedEntity("DEVICE_B0", "CONCEPT", "Updated device B0", tid),
                ),
                relationships=(
                    ExtractedRelationship("PARAM_A0_NEW", "DEVICE_B0", "revised applies_to", 6.0, tid),
                ),
                input_tokens=1200,
                output_tokens=250,
                llm_calls=1,
            )

        base = run_pglr_update(tables, new_corpus, extractor=extractor, report_llm=_mock_report_llm, chunker=split_sections)
        base_mt = run_pglr_update(
            tables, new_corpus, extractor=extractor, report_llm=_mock_report_llm, chunker=split_sections, max_workers=4
        )
        # Concurrency produces identical deterministic outputs and counts.
        self.assertEqual(base["metrics"]["cost"]["total_tokens"], base_mt["metrics"]["cost"]["total_tokens"])
        self.assertEqual(
            list(base["tables"]["community_reports"]["community"]),
            list(base_mt["tables"]["community_reports"]["community"]),
        )

        # A1: w/o Chunk Reuse -> re-extracts ALL 20 chunks instead of 1!
        a1 = run_pglr_update(
            tables,
            new_corpus,
            extractor=extractor,
            report_llm=_mock_report_llm,
            chunker=split_sections,
            ablation=PGLRAblationConfig(disable_chunk_reuse=True),
        )
        self.assertEqual(a1["metrics"]["cost"]["extraction"]["calls"], 20)
        self.assertEqual(base["metrics"]["cost"]["extraction"]["calls"], 1)

        # A3: w/o Selective Report Reuse -> regenerates ALL reports (0% report reuse)!
        a3 = run_pglr_update(
            tables,
            new_corpus,
            extractor=extractor,
            report_llm=_mock_report_llm,
            chunker=split_sections,
            ablation=PGLRAblationConfig(disable_selective_report_reuse=True),
        )
        self.assertEqual(a3["metrics"]["locality"]["reused_reports"], 0)
        self.assertGreater(a3["metrics"]["cost"]["reports"]["calls"], base["metrics"]["cost"]["reports"]["calls"])

    def test_controlled_one_retry_recovers_malformed_json_and_meters_honestly(self):
        tables = _build_multi_doc_index(4)
        new_corpus = {str(r["title"]): str(r["text"]) for _, r in tables["documents"].iterrows()}
        del new_corpus["STD_00-2015.txt"]
        new_corpus["STD_00-2025.txt"] = "Document 0 Section 1 REVISED.\n\nDocument 0 Section 2: testing method B0 and procedure P0."

        def split_sections(text: str):
            return [(part, 200) for part in text.split("\n\n") if part.strip()]

        def extractor(tid: str, _text: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(ExtractedEntity("PARAM_A0_NEW", "CONCEPT", "New", tid), ExtractedEntity("DEVICE_B0", "CONCEPT", "B0", tid)),
                relationships=(ExtractedRelationship("PARAM_A0_NEW", "DEVICE_B0", "links", 5.0, tid),),
                input_tokens=100,
                output_tokens=50,
                llm_calls=1,
            )

        seen_prompts: dict[str, int] = {}

        def flaky_report_llm(prompt: str) -> ModelResult:
            key = prompt.split("\n注意：")[0]
            seen_prompts[key] = seen_prompts.get(key, 0) + 1
            if seen_prompts[key] == 1:
                return ModelResult(
                    model="flaky-mock",
                    prompt=prompt,
                    raw_response="{bad json",
                    text="{bad json",
                    usage={"input_tokens": 100, "output_tokens": 20, "cache_hit_tokens": 0, "cost_cny": 0.00036},
                    http_status=200,
                    error=None,
                    provider_called=True,
                )
            # Second attempt returns fenced valid JSON -> must parse and succeed!
            good = _mock_report_llm(key)
            return ModelResult(
                model=good.model,
                prompt=prompt,
                raw_response=f"```json\n{good.text}\n```",
                text=f"```json\n{good.text}\n```",
                usage=good.usage,
                http_status=200,
                error=None,
                provider_called=True,
            )

        res = run_pglr_update(
            tables,
            new_corpus,
            extractor=extractor,
            report_llm=flaky_report_llm,
            chunker=split_sections,
            max_report_retries=1,
        )
        m = res["metrics"]
        self.assertEqual(m["correctness"]["failed_report_count"], 0)
        self.assertGreaterEqual(m["cost"]["reports"]["retry_calls"], 1)
        self.assertEqual(m["cost"]["reports"]["calls"], 2 * m["locality"]["regenerated_reports"])

    def test_empty_graphrag_tables_builds_clean_initial_index(self):
        init_corpus = {
            "D1.txt": "Alpha clause 1",
            "D2.txt": "Beta clause 1",
        }

        def ext(tid: str, text: str) -> ChunkExtractionOutput:
            tag = "A" if "Alpha" in text else "B"
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity(f"{tag}_1", "CONCEPT", "desc1", tid),
                    ExtractedEntity(f"{tag}_2", "CONCEPT", "desc2", tid),
                ),
                relationships=(ExtractedRelationship(f"{tag}_1", f"{tag}_2", "rel", 5.0, tid),),
                input_tokens=100,
                output_tokens=50,
                llm_calls=1,
            )

        res = run_pglr_update(
            empty_graphrag_tables(),
            init_corpus,
            extractor=ext,
            report_llm=_mock_report_llm,
            chunker=lambda t: [(t, 50)],
            force_full_rebuild=True,
        )
        self.assertEqual(len(res["tables"]["documents"]), 2)
        self.assertEqual(len(res["tables"]["entities"]), 4)
        self.assertGreaterEqual(len(res["tables"]["communities"]), 2)
        self.assertEqual(res["metrics"]["correctness"]["failed_report_count"], 0)

    def test_qa_hybrid_retriever_detects_naive_append_stale_leakage_and_pglr_zero_stale(self):
        init_tables = _build_multi_doc_index(4)
        new_corpus = {str(r["title"]): str(r["text"]) for _, r in init_tables["documents"].iterrows()}
        del new_corpus["STD_00-2015.txt"]
        new_corpus["STD_00-2025.txt"] = (
            "Document 0 Section 1 REVISED: technical specification A0_NEW and limit 40%.\n\n"
            "Document 0 Section 2: testing method B0 and procedure P0."
        )

        def split_sections(text: str):
            return [(part, 200) for part in text.split("\n\n") if part.strip()]

        def extractor(tid: str, _text: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("PARAM_A0_NEW", "CONCEPT", "Revised limit 40%", tid),
                    ExtractedEntity("DEVICE_B0", "CONCEPT", "Updated device B0", tid),
                ),
                relationships=(ExtractedRelationship("PARAM_A0_NEW", "DEVICE_B0", "revised applies_to", 6.0, tid),),
                input_tokens=100,
                output_tokens=50,
                llm_calls=1,
            )

        pglr_res = run_pglr_update(
            init_tables, new_corpus, extractor=extractor, report_llm=_mock_report_llm, chunker=split_sections
        )
        naive_tables = build_naive_append_tables(init_tables, pglr_res["tables"])

        retr_pglr = GraphRAGHybridRetriever(pglr_res["tables"], retired_doc_titles=("STD_00-2015.txt",))
        retr_naive = GraphRAGHybridRetriever(naive_tables, retired_doc_titles=("STD_00-2015.txt",))

        q = "Document 0 Section 1 technical specification A0 limit"
        ctx_pglr = retr_pglr.retrieve(q)
        ctx_naive = retr_naive.retrieve(q)

        self.assertFalse(ctx_pglr.has_stale_leakage)
        self.assertTrue(ctx_naive.has_stale_leakage)
        self.assertGreaterEqual(ctx_naive.stale_text_unit_hits, 1)
        self.assertIn("yy/t1122-2017", tokenize_zh_en("依据 YY/T 1122—2017 检验"))
        self.assertEqual(compute_objective_pattern_recall("硬度 40 HRC / 400 HV10", ["40", "400"]), 1.0)

    def test_v12_monotonic_hrid_eliminates_reused_report_citation_drift(self):
        """Regression test for Audit Bug #1: reused reports MUST have 0 mismatched entity/rel citations."""
        init_tables = _build_multi_doc_index(6)
        # Inject real [Data: Entities (...); Relationships (...)] citations into every initial report!
        ent_hrid_by_id = dict(zip(init_tables["entities"]["id"], init_tables["entities"]["human_readable_id"]))
        rel_hrid_by_id = dict(zip(init_tables["relationships"]["id"], init_tables["relationships"]["human_readable_id"]))
        comm_ents = dict(zip(init_tables["communities"]["community"], init_tables["communities"]["entity_ids"]))
        comm_rels = dict(zip(init_tables["communities"]["community"], init_tables["communities"]["relationship_ids"]))
        updated_fc = []
        for _, r in init_tables["community_reports"].iterrows():
            cid = int(r["community"])
            ehs = [str(ent_hrid_by_id[e]) for e in comm_ents.get(cid, ()) if e in ent_hrid_by_id][:3]
            rhs = [str(rel_hrid_by_id[x]) for x in comm_rels.get(cid, ()) if x in rel_hrid_by_id][:3]
            cite = f"[Data: Entities ({', '.join(ehs)}); Relationships ({', '.join(rhs)})]"
            updated_fc.append(f"{r['full_content']}\n{cite}")
        init_tables["community_reports"] = init_tables["community_reports"].copy()
        init_tables["community_reports"]["full_content"] = updated_fc

        # Replace Doc 0 with a new doc introducing alphabetically-earlier entities ('AAA_NEW_PARAM')!
        new_corpus = {str(r["title"]): str(r["text"]) for _, r in init_tables["documents"].iterrows()}
        del new_corpus["STD_00-2015.txt"]
        new_corpus["STD_00-2025.txt"] = "AAA revised doc 0 content"

        def ext(tid: str, _txt: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("AAA_NEW_PARAM", "PARAMETER", "New param", tid),
                    ExtractedEntity("AAA_NEW_DEVICE", "DEVICE", "New device", tid),
                ),
                relationships=(ExtractedRelationship("AAA_NEW_PARAM", "AAA_NEW_DEVICE", "applies", 5.0, tid),),
                input_tokens=100,
                output_tokens=50,
                llm_calls=1,
            )

        res = run_pglr_update(
            init_tables,
            new_corpus,
            extractor=ext,
            report_llm=_mock_report_llm,
            chunker=lambda t: [(t, 50)],
        )
        c = res["metrics"]["correctness"]
        self.assertGreater(c["reused_report_checked_count"], 0)
        self.assertGreater(c["reused_report_checked_refs"], 0)
        self.assertEqual(c["reused_report_citation_mismatch_count"], 0)
        self.assertEqual(c["reused_report_mismatched_refs"], 0)
        # Newly added entities MUST receive strictly larger hrids than the old max!
        old_max_hrid = int(init_tables["entities"]["human_readable_id"].max())
        new_ents = res["tables"]["entities"]
        aaa_hrid = int(new_ents.loc[new_ents["title"] == "AAA_NEW_PARAM", "human_readable_id"].iloc[0])
        self.assertGreater(aaa_hrid, old_max_hrid)

    def test_v12_transitive_ancestor_rollup_and_full_level0_coverage(self):
        """Regression test for Audit Bug #3: 0 orphan parents, 0 duplicate level-0, 100% level-0 rel-entity coverage."""
        import pandas as pd

        # Build a 3-level hierarchy:
        #   Level 0: C0 (parent=-1, children=[C1_a, C1_b])
        #   Level 1: C1_a (parent=C0, children=[C2_untouched, C2_affected])  <-- C1_a is ancestor_rollup!
        #            C1_b (parent=C0, children=[C2_affected2])               <-- C1_b is affected!
        #   Level 2: C2_untouched (E_U1, E_U2), C2_affected (E_M, E_DEL), C2_affected2 (E_B1, E_B2)
        # Note: C0's direct children are C1_a (ancestor_rollup) and C1_b (affected) -> NEITHER is directly untouched!
        # Under old v1.1 bug, C0 was deleted, orphaning C1_a and leaving E_U1/E_U2 without Level 0!
        # Also E_M's only remaining edge connects to E_U1 (untouched) -> degree 0 in local_edges!
        docs = pd.DataFrame([
            {"id": "d_keep", "human_readable_id": 0, "title": "KEEP.txt", "text": "keep text", "text_unit_ids": ["u_keep"], "creation_date": "2026-01-01", "raw_data": None},
            {"id": "d_old", "human_readable_id": 1, "title": "OLD.txt", "text": "old text", "text_unit_ids": ["u_old"], "creation_date": "2026-01-01", "raw_data": None},
        ])
        tus = pd.DataFrame([
            {"id": "u_keep", "human_readable_id": 0, "text": "keep text", "n_tokens": 10, "document_id": "d_keep", "entity_ids": [], "relationship_ids": [], "covariate_ids": []},
            {"id": "u_old", "human_readable_id": 1, "text": "old text", "n_tokens": 10, "document_id": "d_old", "entity_ids": [], "relationship_ids": [], "covariate_ids": []},
        ])
        ents = pd.DataFrame([
            {"id": "e_u1", "human_readable_id": 0, "title": "E_U1", "type": "C", "description": "u1", "text_unit_ids": ["u_keep"], "frequency": 1, "degree": 2},
            {"id": "e_u2", "human_readable_id": 1, "title": "E_U2", "type": "C", "description": "u2", "text_unit_ids": ["u_keep"], "frequency": 1, "degree": 1},
            {"id": "e_m", "human_readable_id": 2, "title": "E_M", "type": "C", "description": "m", "text_unit_ids": ["u_keep", "u_old"], "frequency": 2, "degree": 2},
            {"id": "e_del", "human_readable_id": 3, "title": "E_DEL", "type": "C", "description": "del", "text_unit_ids": ["u_old"], "frequency": 1, "degree": 1},
            {"id": "e_b1", "human_readable_id": 4, "title": "E_B1", "type": "C", "description": "b1", "text_unit_ids": ["u_keep"], "frequency": 1, "degree": 1},
            {"id": "e_b2", "human_readable_id": 5, "title": "E_B2", "type": "C", "description": "b2", "text_unit_ids": ["u_keep", "u_old"], "frequency": 2, "degree": 1},
        ])
        rels = pd.DataFrame([
            {"id": "r_u", "human_readable_id": 0, "source": "E_U1", "target": "E_U2", "description": "u", "weight": 5.0, "combined_degree": 3, "text_unit_ids": ["u_keep"]},
            {"id": "r_mu", "human_readable_id": 1, "source": "E_M", "target": "E_U1", "description": "mu", "weight": 5.0, "combined_degree": 4, "text_unit_ids": ["u_keep"]},
            {"id": "r_md", "human_readable_id": 2, "source": "E_M", "target": "E_DEL", "description": "md", "weight": 5.0, "combined_degree": 3, "text_unit_ids": ["u_old"]},
            {"id": "r_b", "human_readable_id": 3, "source": "E_B1", "target": "E_B2", "description": "b", "weight": 5.0, "combined_degree": 2, "text_unit_ids": ["u_keep"]},
        ])
        # Add 10 untouched dummy communities so affected_comm_ratio stays well below 0.65!
        comm_rows = [
            {"id": "c0", "human_readable_id": 0, "community": 0, "level": 0, "parent": -1, "children": [1, 2], "title": "C0", "entity_ids": ["e_u1", "e_u2", "e_m", "e_del", "e_b1", "e_b2"], "relationship_ids": ["r_u", "r_mu", "r_md", "r_b"], "text_unit_ids": ["u_keep", "u_old"], "period": "2026-01-01", "size": 6},
            {"id": "c1", "human_readable_id": 1, "community": 1, "level": 1, "parent": 0, "children": [3, 4], "title": "C1", "entity_ids": ["e_u1", "e_u2", "e_m", "e_del"], "relationship_ids": ["r_u", "r_mu", "r_md"], "text_unit_ids": ["u_keep", "u_old"], "period": "2026-01-01", "size": 4},
            {"id": "c2", "human_readable_id": 2, "community": 2, "level": 1, "parent": 0, "children": [5], "title": "C2", "entity_ids": ["e_b1", "e_b2"], "relationship_ids": ["r_b"], "text_unit_ids": ["u_keep", "u_old"], "period": "2026-01-01", "size": 2},
            {"id": "c3", "human_readable_id": 3, "community": 3, "level": 2, "parent": 1, "children": [], "title": "C3", "entity_ids": ["e_u1", "e_u2"], "relationship_ids": ["r_u"], "text_unit_ids": ["u_keep"], "period": "2026-01-01", "size": 2},
            {"id": "c4", "human_readable_id": 4, "community": 4, "level": 2, "parent": 1, "children": [], "title": "C4", "entity_ids": ["e_m", "e_del"], "relationship_ids": ["r_md"], "text_unit_ids": ["u_old"], "period": "2026-01-01", "size": 2},
            {"id": "c5", "human_readable_id": 5, "community": 5, "level": 2, "parent": 2, "children": [], "title": "C5", "entity_ids": ["e_b1", "e_b2"], "relationship_ids": ["r_b"], "text_unit_ids": ["u_keep", "u_old"], "period": "2026-01-01", "size": 2},
        ]
        for k in range(10, 22):
            comm_rows.append({"id": f"c{k}", "human_readable_id": k, "community": k, "level": 0, "parent": -1, "children": [], "title": f"C{k}", "entity_ids": [], "relationship_ids": [], "text_unit_ids": ["u_keep"], "period": "2026-01-01", "size": 0})
        comms = pd.DataFrame(comm_rows)
        reps = pd.DataFrame([
            {"id": f"rep{r['community']}", "human_readable_id": r["community"], "community": r["community"], "level": r["level"], "parent": r["parent"], "children": r["children"], "title": r["title"], "summary": "s", "full_content": "s", "rank": 5.0, "rating_explanation": "ok", "findings": [], "full_content_json": "{}", "period": "2026-01-01", "size": r["size"]}
            for r in comm_rows
        ])
        old_tables = {"documents": docs, "text_units": tus, "entities": ents, "relationships": rels, "communities": comms, "community_reports": reps}

        new_corpus = {"KEEP.txt": "keep text", "NEW.txt": "new text"}

        def ext(tid: str, _txt: str) -> ChunkExtractionOutput:
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("E_NEW1", "C", "n1", tid),
                    ExtractedEntity("E_NEW2", "C", "n2", tid),
                ),
                relationships=(ExtractedRelationship("E_NEW1", "E_NEW2", "nn", 5.0, tid),),
                input_tokens=50,
                output_tokens=20,
                llm_calls=1,
            )

        res = run_pglr_update(
            old_tables,
            new_corpus,
            extractor=ext,
            report_llm=_mock_report_llm,
            chunker=lambda t: [(t, 10)],
        )
        self.assertEqual(res["metrics"]["community_mode"], "LOCAL_RECONSTRUCTION")
        c = res["metrics"]["correctness"]
        self.assertEqual(c["orphan_parent_community_count"], 0)
        self.assertEqual(c["rel_entity_level0_missing_count"], 0)
        self.assertEqual(c["rel_entity_any_level_missing_count"], 0)
        self.assertEqual(c["level0_duplicate_entity_count"], 0)
        self.assertEqual(c["level0_entity_coverage_ratio"], 1.0)

    def test_naive_append_tables_collision_free_ids_and_parents(self):
        from graphrag.index.update.incremental.qa_eval import build_naive_append_tables

        init_tables = _build_multi_doc_index(4)
        # Case 1: Appending tables that reuse community IDs AND have new IDs right above max_old_cid
        # (reproducing the exact F03 collision scenario on 396-404).
        max_old = int(init_tables["communities"]["community"].max())
        upd_comm = pd.DataFrame([
            {"id": "c_dup", "human_readable_id": 0, "community": 0, "level": 0, "parent": -1, "children": [max_old + 1], "title": "Upd0", "entity_ids": [], "relationship_ids": [], "text_unit_ids": [], "period": "2026-01-01", "size": 1},
            {"id": "c_hi", "human_readable_id": max_old + 1, "community": max_old + 1, "level": 1, "parent": 0, "children": [], "title": "UpdHi", "entity_ids": [], "relationship_ids": [], "text_unit_ids": [], "period": "2026-01-01", "size": 1},
        ])
        upd_rep = pd.DataFrame([
            {"id": "r_dup", "human_readable_id": 0, "community": 0, "level": 0, "parent": -1, "children": [max_old + 1], "title": "Rep0", "summary": "s", "full_content": "s", "rank": 5.0, "rating_explanation": "ok", "findings": [], "full_content_json": "{}", "period": "2026-01-01", "size": 1},
            {"id": "r_hi", "human_readable_id": max_old + 1, "community": max_old + 1, "level": 1, "parent": 0, "children": [], "title": "RepHi", "summary": "s", "full_content": "s", "rank": 5.0, "rating_explanation": "ok", "findings": [], "full_content_json": "{}", "period": "2026-01-01", "size": 1},
        ])
        upd_tables = {
            "documents": init_tables["documents"].iloc[0:0].copy(),
            "text_units": init_tables["text_units"].iloc[0:0].copy(),
            "entities": init_tables["entities"].iloc[0:0].copy(),
            "relationships": init_tables["relationships"].iloc[0:0].copy(),
            "communities": upd_comm,
            "community_reports": upd_rep,
        }
        merged = build_naive_append_tables(init_tables, upd_tables)
        self.assertTrue(merged["communities"]["id"].is_unique)
        self.assertTrue(merged["communities"]["community"].is_unique)
        self.assertTrue(merged["community_reports"]["id"].is_unique)
        self.assertTrue(merged["community_reports"]["community"].is_unique)
        valid_cids = set(int(c) for c in merged["communities"]["community"])
        for p in merged["communities"]["parent"]:
            self.assertTrue(int(p) == -1 or int(p) in valid_cids)


    def test_same_title_replacement_after_parquet_roundtrip(self):
        calls = []

        def extract(tid, text):
            calls.append(text)
            return ChunkExtractionOutput(
                entities=(
                    ExtractedEntity("DEVICE", "PRODUCT", text, tid),
                    ExtractedEntity(text, "PROPERTY", text, tid),
                ),
                relationships=(ExtractedRelationship("DEVICE", text, text, 1.0, tid),),
            )

        def update(tables, limit, output=None):
            return run_pglr_update(
                tables,
                {"manual": limit, "spec": "INDOOR"},
                extractor=extract,
                report_llm=_mock_report_llm,
                chunker=lambda text: [(text, 1)],
                output_dir=output,
            )

        with tempfile.TemporaryDirectory() as tmp:
            update(empty_graphrag_tables(), "LIMIT60", Path(tmp))
            calls.clear()
            result = update(load_graphrag_tables(Path(tmp)), "LIMIT55")

        self.assertEqual(calls, ["LIMIT55"])
        entities = result["tables"]["entities"].set_index("title")
        self.assertNotIn("LIMIT60", entities.index)
        self.assertIn("LIMIT55", entities.loc["DEVICE", "description"])
        self.assertIn("INDOOR", entities.loc["DEVICE", "description"])
        self.assertNotIn("LIMIT60", entities.loc["DEVICE", "description"])
        self.assertEqual(len(entities.loc["DEVICE", "text_unit_ids"]), 2)
        self.assertEqual(result["metrics"]["correctness"]["failed_report_count"], 0)


if __name__ == "__main__":
    unittest.main()
