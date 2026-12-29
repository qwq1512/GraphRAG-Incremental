"""End-to-end GraphRAG Hybrid Retrieval & Blind QA Evaluation for PGLR vs Full Rebuild vs Naive Append."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import json
import math
import re
from typing import Callable, Mapping

import pandas as pd

from .model_result import ModelResult, _unique
from .provenance_graph import _as_str_list

QAModelFn = Callable[[str], ModelResult]

_STD_RE = re.compile(
    r"(?:gb/t|gb|yy/t|yy|iso|iec|astm|qb/t|qb)\s*[a-z]?\s*\d+(?:\.\d+)*(?:[-—]\d{2,4})?",
    flags=re.IGNORECASE,
)
_ALNUM_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)*(?:-[a-z0-9]+)*", flags=re.IGNORECASE)
_ZH_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_zh_en(text: str) -> list[str]:
    """Dependency-free Chinese/English + medical standard ID tokenizer for deterministic BM25 retrieval."""
    if not text:
        return []
    norm = re.sub(r"[—–－]+", "-", text.lower())
    tokens: list[str] = []

    # 1. High-salience standard identifiers (boosted by canonical forms)
    for m in _STD_RE.findall(norm):
        compact = re.sub(r"\s+", "", m)
        tokens.append(compact)
        tokens.append(compact)  # exact standard-ID boost
        num_only = re.search(r"\d+(?:\.\d+)*(?:-\d{2,4})?", compact)
        if num_only:
            tokens.append(num_only.group(0))

    # 2. Alphanumeric / numeric tokens (clause numbers, parameters, codes)
    for m in _ALNUM_RE.findall(norm):
        if len(m) >= 2 or m.isdigit():
            tokens.append(m)

    # 3. Chinese character bigrams (+ unigrams for 1-char runs)
    for run in _ZH_RUN_RE.findall(norm):
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


class BM25Index:
    """Exact Okapi BM25 scorer (k1=1.5, b=0.75) for deterministic GraphRAG table retrieval."""

    def __init__(self, docs: list[str], *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.n_docs = len(docs)
        self.tf: list[Counter[str]] = []
        self.doc_len: list[int] = []
        df: Counter[str] = Counter()
        for doc in docs:
            toks = tokenize_zh_en(doc)
            c = Counter(toks)
            self.tf.append(c)
            self.doc_len.append(len(toks))
            for tok in c:
                df[tok] += 1
        self.avgdl = (sum(self.doc_len) / self.n_docs) if self.n_docs > 0 else 1.0
        self.idf = {
            tok: math.log(1.0 + (self.n_docs - freq + 0.5) / (freq + 0.5))
            for tok, freq in df.items()
        }

    def score_all(self, query: str) -> list[float]:
        q_toks = tokenize_zh_en(query)
        if not q_toks or self.n_docs == 0:
            return [0.0] * self.n_docs
        scores = [0.0] * self.n_docs
        for idx in range(self.n_docs):
            c = self.tf[idx]
            dl = self.doc_len[idx]
            denom_base = self.k1 * (1.0 - self.b + self.b * (dl / max(1e-9, self.avgdl)))
            s = 0.0
            for tok in q_toks:
                f = c.get(tok, 0)
                if f > 0:
                    s += self.idf.get(tok, 0.0) * (f * (self.k1 + 1.0)) / (f + denom_base)
            scores[idx] = s
        return scores

    def top_k(self, query: str, k: int) -> list[tuple[int, float]]:
        scores = self.score_all(query)
        ranked = sorted(enumerate(scores), key=lambda x: (-x[1], x[0]))
        return [(i, s) for i, s in ranked[:k] if s > 0.0]


@dataclass(frozen=True)
class RetrievedContext:
    """GraphRAG hybrid retrieved context + objective stale-leakage audit."""

    context_text: str
    report_ids: tuple[int, ...]
    entity_titles: tuple[str, ...]
    relationship_count: int
    text_unit_ids: tuple[str, ...]
    source_doc_titles: tuple[str, ...]
    stale_text_unit_hits: int
    stale_entity_hits: int
    stale_report_hits: int

    @property
    def has_stale_leakage(self) -> bool:
        return (self.stale_text_unit_hits + self.stale_entity_hits + self.stale_report_hits) > 0


class GraphRAGHybridRetriever:
    """Deterministic GraphRAG Local + Global Hybrid Retriever over standard Parquet tables."""

    def __init__(
        self,
        tables: Mapping[str, pd.DataFrame],
        *,
        retired_doc_titles: tuple[str, ...] = (),
    ) -> None:
        self.docs_df = tables["documents"].reset_index(drop=True)
        self.tus_df = tables["text_units"].reset_index(drop=True)
        self.ents_df = tables["entities"].reset_index(drop=True)
        self.rels_df = tables["relationships"].reset_index(drop=True)
        self.comms_df = tables["communities"].reset_index(drop=True)
        self.reps_df = tables["community_reports"].reset_index(drop=True)

        self.doc_title_by_id = {str(r["id"]): str(r["title"]) for _, r in self.docs_df.iterrows()}
        retired_set = set(retired_doc_titles)
        self.retired_doc_ids = {did for did, title in self.doc_title_by_id.items() if title in retired_set}
        self.retired_tu_ids = {
            str(r["id"]) for _, r in self.tus_df.iterrows() if str(r["document_id"]) in self.retired_doc_ids
        }
        self.comm_tus_by_cid = {
            int(r["community"]): set(_as_str_list(r.get("text_unit_ids")))
            for _, r in self.comms_df.iterrows()
        }

        rep_texts = [
            f"{r.get('title', '')}\n{r.get('summary', '')}\n{str(r.get('full_content', ''))[:1600]}"
            for _, r in self.reps_df.iterrows()
        ]
        ent_texts = [
            f"{r.get('title', '')} ({r.get('type', '')}): {str(r.get('description', ''))[:400]}"
            for _, r in self.ents_df.iterrows()
        ]
        tu_texts = [
            f"[{self.doc_title_by_id.get(str(r['document_id']), '')}]\n{str(r.get('text', ''))}"
            for _, r in self.tus_df.iterrows()
        ]

        self.rep_bm25 = BM25Index(rep_texts)
        self.ent_bm25 = BM25Index(ent_texts)
        self.tu_bm25 = BM25Index(tu_texts)
        self.tu_idx_by_id = {str(r["id"]): idx for idx, r in self.tus_df.iterrows()}

    def retrieve(
        self,
        question: str,
        *,
        query_mode: str = "local",
        top_reports: int = 4,
        top_entities: int = 10,
        top_rels: int = 12,
        top_chunks: int = 4,
    ) -> RetrievedContext:
        n_rep = max(top_reports, 6) if query_mode == "global" else top_reports
        n_chk = max(top_chunks, 5) if query_mode == "global" else top_chunks

        # 1. Community Reports (Global + Community Summary layer)
        rep_hits = self.rep_bm25.top_k(question, n_rep)
        rep_lines: list[str] = []
        rep_cids: list[int] = []
        stale_rep_hits = 0
        linked_tu_boost: Counter[str] = Counter()

        for ridx, _score in rep_hits:
            row = self.reps_df.iloc[ridx]
            cid = int(row["community"])
            rep_cids.append(cid)
            ctus = self.comm_tus_by_cid.get(cid, set())
            if ctus & self.retired_tu_ids:
                stale_rep_hits += 1
            for tid in ctus:
                linked_tu_boost[tid] += 0.5
            rep_lines.append(
                f"- [社区 {cid} | L{int(row['level'])}] {row.get('title', '')}: "
                f"{str(row.get('summary', ''))[:360]}"
            )

        # 2. Entities & 1-hop Relationships (Local Graph layer)
        ent_hits = self.ent_bm25.top_k(question, top_entities)
        ent_titles: list[str] = []
        ent_title_set: set[str] = set()
        ent_lines: list[str] = []
        stale_ent_hits = 0

        for eidx, _score in ent_hits:
            row = self.ents_df.iloc[eidx]
            title = str(row["title"])
            ent_titles.append(title)
            ent_title_set.add(title)
            etus = set(_as_str_list(row.get("text_unit_ids")))
            if etus and etus.issubset(self.retired_tu_ids):
                stale_ent_hits += 1
            for tid in etus:
                linked_tu_boost[tid] += 1.5
            ent_lines.append(
                f"- {title} ({row.get('type', '')}): {str(row.get('description', ''))[:220]}"
            )

        rel_lines: list[str] = []
        if ent_title_set and not self.rels_df.empty:
            cand_rels = self.rels_df[
                self.rels_df["source"].isin(ent_title_set) | self.rels_df["target"].isin(ent_title_set)
            ].copy()
            if not cand_rels.empty:
                cand_rels = cand_rels.sort_values(by="weight", ascending=False).head(top_rels)
                for _, rrow in cand_rels.iterrows():
                    rel_lines.append(
                        f"- {rrow['source']} -> {rrow['target']}: {str(rrow.get('description', ''))[:180]}"
                    )

        # 3. Provenance-Boosted Source Text Units (Exact clause evidence layer)
        tu_scores = self.tu_bm25.score_all(question)
        for tid, bonus in linked_tu_boost.items():
            tidx = self.tu_idx_by_id.get(tid)
            if tidx is not None and tu_scores[tidx] > 0.0:
                tu_scores[tidx] += bonus
        tu_ranked = sorted(enumerate(tu_scores), key=lambda x: (-x[1], x[0]))[:n_chk]

        tu_lines: list[str] = []
        tu_ids: list[str] = []
        src_docs: list[str] = []
        stale_tu_hits = 0
        for tidx, sc in tu_ranked:
            if sc <= 0.0:
                continue
            row = self.tus_df.iloc[tidx]
            tid = str(row["id"])
            did = str(row["document_id"])
            dtitle = self.doc_title_by_id.get(did, did)
            tu_ids.append(tid)
            src_docs.append(dtitle)
            if tid in self.retired_tu_ids:
                stale_tu_hits += 1
            tu_lines.append(f"### 来源文档：{dtitle}\n{str(row['text'])[:1500]}")

        sections = [
            "【社区报告 Community Reports】\n" + ("\n".join(rep_lines) if rep_lines else "（无）"),
            "【关键实体 Entities】\n" + ("\n".join(ent_lines) if ent_lines else "（无）"),
            "【实体关系 Relationships】\n" + ("\n".join(rel_lines) if rel_lines else "（无）"),
            "【原始标准条款片段 Source Text Units】\n" + ("\n\n".join(tu_lines) if tu_lines else "（无）"),
        ]
        return RetrievedContext(
            context_text="\n\n".join(sections),
            report_ids=tuple(rep_cids),
            entity_titles=tuple(ent_titles),
            relationship_count=len(rel_lines),
            text_unit_ids=tuple(tu_ids),
            source_doc_titles=tuple(dict.fromkeys(src_docs)),
            stale_text_unit_hits=stale_tu_hits,
            stale_entity_hits=stale_ent_hits,
            stale_report_hits=stale_rep_hits,
        )


def build_naive_append_tables(
    init_tables: Mapping[str, pd.DataFrame],
    updated_tables: Mapping[str, pd.DataFrame],
) -> dict[str, pd.DataFrame]:
    """Construct a collision-free Naive Append-Only Incremental baseline (no revocation of retired docs).

    Appends new documents/chunks/entities/relationships/communities/reports from ``updated_tables``
    onto ``init_tables`` while leaving all retired old records active. Guarantees zero duplicate
    primary ``id`` values, zero duplicate ``community`` integers, and intact parent/child pointers.
    """
    out: dict[str, pd.DataFrame] = {}

    # 1. Documents & Text Units: keep all old + append unseen IDs (remapping human_readable_id monotonically)
    for name in ("documents", "text_units"):
        old_df = init_tables[name].copy()
        new_df = updated_tables[name].copy()
        old_ids = set(old_df["id"].astype(str)) if not old_df.empty else set()
        added_df = new_df[~new_df["id"].astype(str).isin(old_ids)].copy() if not new_df.empty else new_df.copy()
        if not added_df.empty and "human_readable_id" in old_df.columns and "human_readable_id" in added_df.columns:
            max_hrid = int(old_df["human_readable_id"].max()) if not old_df.empty else -1
            added_df["human_readable_id"] = list(range(max_hrid + 1, max_hrid + 1 + len(added_df)))
        out[name] = pd.concat([old_df, added_df], ignore_index=True)

    # 2. Entities & Relationships: append unseen rows; for same-ID rows append new text_unit_ids & descriptions
    for name in ("entities", "relationships"):
        old_df = init_tables[name].copy()
        new_df = updated_tables[name].copy()
        if old_df.empty:
            out[name] = new_df.reset_index(drop=True)
            continue
        if new_df.empty:
            out[name] = old_df.reset_index(drop=True)
            continue

        old_id_to_idx = {str(rid): idx for idx, rid in enumerate(old_df["id"].astype(str))}
        unseen_rows = []
        for _, row in new_df.iterrows():
            rid = str(row["id"])
            if rid in old_id_to_idx:
                idx = old_id_to_idx[rid]
                if "text_unit_ids" in old_df.columns and "text_unit_ids" in new_df.columns:
                    merged_tus = list(dict.fromkeys(_as_str_list(old_df.at[idx, "text_unit_ids"]) + _as_str_list(row["text_unit_ids"])))
                    old_df.at[idx, "text_unit_ids"] = merged_tus
                if "description" in old_df.columns and "description" in new_df.columns:
                    old_desc = str(old_df.at[idx, "description"] or "").strip()
                    new_desc = str(row["description"] or "").strip()
                    if new_desc and new_desc not in old_desc:
                        old_df.at[idx, "description"] = f"{old_desc}\n{new_desc}".strip() if old_desc else new_desc
            else:
                unseen_rows.append(row)

        if unseen_rows:
            added_df = pd.DataFrame(unseen_rows)
            if "human_readable_id" in old_df.columns and "human_readable_id" in added_df.columns:
                max_hrid = int(old_df["human_readable_id"].max())
                added_df["human_readable_id"] = list(range(max_hrid + 1, max_hrid + 1 + len(added_df)))
            out[name] = pd.concat([old_df, added_df], ignore_index=True)
        else:
            out[name] = old_df.reset_index(drop=True)

    # 3. Communities & Reports: keep all old + append new communities/reports with strictly disjoint IDs & cids
    old_comm = init_tables["communities"].copy()
    new_comm = updated_tables["communities"].copy()
    old_rep = init_tables["community_reports"].copy()
    new_rep = updated_tables["community_reports"].copy()

    old_cids = set(int(c) for c in old_comm["community"].tolist()) if not old_comm.empty else set()
    old_comm_ids = set(old_comm["id"].astype(str)) if not old_comm.empty else set()
    old_rep_ids = set(old_rep["id"].astype(str)) if not old_rep.empty else set()

    # Append every community/report from updated_tables that isn't already an identical retained old record
    if not new_rep.empty:
        added_rep = new_rep[~new_rep["id"].astype(str).isin(old_rep_ids)].copy()
    else:
        added_rep = new_rep.copy()

    if not new_comm.empty:
        # Include all communities referenced by added_rep plus any new community row not in old_comm_ids
        added_rep_cids = set(int(c) for c in added_rep["community"].tolist()) if not added_rep.empty else set()
        added_comm = new_comm[
            (~new_comm["id"].astype(str).isin(old_comm_ids)) | (new_comm["community"].isin(added_rep_cids))
        ].copy()
        # Deduplicate added_comm by community integer if needed
        added_comm = added_comm.drop_duplicates(subset=["community"], keep="first").copy()
    else:
        added_comm = new_comm.copy()

    # Remap EVERY appended community integer strictly above max(old_cids) to prevent any collision
    all_added_cids = sorted(
        set(int(c) for c in added_comm["community"].tolist())
        | (set(int(c) for c in added_rep["community"].tolist()) if not added_rep.empty else set())
    )
    next_cid = max(old_cids, default=-1) + 1
    cid_remap: dict[int, int] = {}
    for c in all_added_cids:
        cid_remap[c] = next_cid
        next_cid += 1

    def _remap_children(val: Any) -> list[int]:
        out_ch: list[int] = []
        if val is None or (isinstance(val, float) and pd.isna(val)):
            return out_ch
        if isinstance(val, (list, tuple, set)):
            items = list(val)
        elif hasattr(val, "tolist"):
            items = list(val.tolist())
        else:
            items = []
        for item in items:
            try:
                ci = int(item)
            except (TypeError, ValueError):
                continue
            if ci in cid_remap:
                out_ch.append(cid_remap[ci])
        return out_ch

    if not added_comm.empty:
        new_c_vals = [cid_remap[int(c)] for c in added_comm["community"]]
        added_comm["community"] = new_c_vals
        added_comm["human_readable_id"] = new_c_vals
        if "parent" in added_comm.columns:
            added_comm["parent"] = [
                cid_remap[int(p)] if (p is not None and not pd.isna(p) and int(p) in cid_remap) else -1
                for p in added_comm["parent"]
            ]
        if "children" in added_comm.columns:
            added_comm["children"] = [_remap_children(ch) for ch in added_comm["children"]]
        # Guarantee unique row `id`
        used_comm_ids = set(old_comm_ids)
        clean_ids: list[str] = []
        for orig_id, nc in zip(added_comm["id"].astype(str), new_c_vals):
            cand = orig_id if orig_id not in used_comm_ids else f"{orig_id}__append_{nc}"
            used_comm_ids.add(cand)
            clean_ids.append(cand)
        added_comm["id"] = clean_ids

    if not added_rep.empty:
        new_r_vals = [cid_remap[int(c)] for c in added_rep["community"]]
        added_rep["community"] = new_r_vals
        added_rep["human_readable_id"] = new_r_vals
        if "parent" in added_rep.columns:
            added_rep["parent"] = [
                cid_remap[int(p)] if (p is not None and not pd.isna(p) and int(p) in cid_remap) else -1
                for p in added_rep["parent"]
            ]
        if "children" in added_rep.columns:
            added_rep["children"] = [_remap_children(ch) for ch in added_rep["children"]]
        used_rep_ids = set(old_rep_ids)
        clean_rids: list[str] = []
        for orig_id, nc in zip(added_rep["id"].astype(str), new_r_vals):
            cand = orig_id if orig_id not in used_rep_ids else f"{orig_id}__append_{nc}"
            used_rep_ids.add(cand)
            clean_rids.append(cand)
        added_rep["id"] = clean_rids

    out["communities"] = pd.concat([old_comm, added_comm], ignore_index=True)
    out["community_reports"] = pd.concat([old_rep, added_rep], ignore_index=True)

    # Hard structural invariants: zero duplicate IDs or community numbers, intact parent links
    assert out["communities"]["id"].is_unique, "Duplicate community row id in Naive Append"
    assert out["communities"]["community"].is_unique, "Duplicate community integer in Naive Append"
    assert out["community_reports"]["id"].is_unique, "Duplicate report row id in Naive Append"
    assert out["community_reports"]["community"].is_unique, "Duplicate report community integer in Naive Append"
    valid_cids = set(int(c) for c in out["communities"]["community"].tolist())
    if "parent" in out["communities"].columns:
        bad_parents = [int(p) for p in out["communities"]["parent"].tolist() if int(p) != -1 and int(p) not in valid_cids]
        assert not bad_parents, f"Orphan parent pointers in Naive Append: {bad_parents[:5]}"
    return out


def build_qa_generation_prompt(question: str, context_text: str) -> str:
    return (
        "你是医疗器械标准 GraphRAG 问答助手。请**仅依据下方检索到的知识图谱上下文**准确、简洁地回答用户问题。\n"
        "规则：\n"
        "1. 优先依据上下文中明确标注的标准编号、发布/实施日期、技术参数与条款内容作答；\n"
        "2. 若上下文中同时出现新旧版本标准信息，请如实反映检索到的内容并明确说明标准编号；\n"
        "3. 禁止编造上下文中未出现的标准编号或数值；若上下文缺少相关信息，请明确说明“上下文未提供”。\n"
        "只返回严格 JSON 对象：{\"answer\":\"完整准确的中文回答（100~300字）\",\"cited_standards\":[\"引用的标准号\"]}。\n\n"
        f"用户问题：{question}\n\n"
        f"检索上下文：\n{context_text}"
    )


def build_blind_judge_prompt(
    question: str,
    gold_answer: str,
    forbidden_stale_claim: str,
    candidate_answer: str,
    context_excerpt: str,
) -> str:
    payload = {
        "question": question,
        "gold_answer": gold_answer,
        "forbidden_stale_claim": forbidden_stale_claim,
        "candidate_answer": candidate_answer,
        "retrieved_context_excerpt": context_excerpt[:2400],
    }
    return (
        "你是严格的医疗器械标准问答盲测评审专家。请对比候选回答与参考标准答案（gold_answer）及禁止旧版错误声明（forbidden_stale_claim），"
        "给出客观公正的评分。\n"
        "评判规则：\n"
        "1. factual_accuracy (0~5整数): 5=关键标准号/数值/要点全部准确完整；4=核心准确仅次要细节略简；3=部分正确有明显遗漏；1~2=关键事实错误或答非所问；0=完全错误或未答出。\n"
        "2. freshness_pass (bool): 对于换版标准问题，是否准确给出了新版现行标准信息（若未涉及换版，则核心事实准确即为 true）。\n"
        "3. stale_hallucination (bool): 候选回答是否把已废止旧标准或旧版废弃条款当作“当前现行有效标准”来回答？（注意：若回答明确说“新版 X 代替了旧版 Y”，属于正确历史说明，不是 stale_hallucination；若将旧版 Y 当作现行标准或与新版混为一谈并列为现行有效，则为 true）。\n"
        "4. faithfulness (0~5整数): 候选回答是否忠实于 retrieved_context_excerpt，无凭空编造。\n"
        "只返回严格 JSON 对象：{\"factual_accuracy\":5,\"freshness_pass\":true,\"stale_hallucination\":false,\"faithfulness\":5,\"reason\":\"<=40字评语\"}。\n"
        + json.dumps(payload, ensure_ascii=False)
    )


def parse_json_object(raw_text: str | None) -> dict | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned, object_pairs_hook=_unique)
        return obj if isinstance(obj, dict) else None
    except (TypeError, ValueError):
        return None


def compute_objective_pattern_recall(answer: str, required_patterns: list[str]) -> float:
    if not required_patterns:
        return 1.0
    low = answer.lower()
    hits = sum(1 for pat in required_patterns if pat.lower() in low)
    return round(hits / len(required_patterns), 4)
