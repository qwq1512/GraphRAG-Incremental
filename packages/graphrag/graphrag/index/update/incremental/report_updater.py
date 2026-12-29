"""Stage 4: Zero-LLM report triage, 100% untouched reuse, and selective report reconstruction."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import re
import uuid
from typing import Callable

import pandas as pd

from .model_result import ModelResult, _unique
from .community_impact import CommunityImpactResult
from .provenance_graph import GraphUpdateResult, _as_str_list

ReportGeneratorLLM = Callable[[str], ModelResult]


@dataclass(frozen=True)
class ReportUpdateResult:
    community_reports: pd.DataFrame
    reused_report_communities: tuple[int, ...]
    deleted_report_communities: tuple[int, ...]
    regenerated_report_communities: tuple[int, ...]
    failed_report_communities: tuple[int, ...]
    report_calls: int
    report_input_tokens: int
    report_output_tokens: int
    report_cache_hit_tokens: int
    report_billed_cny: float
    report_all_miss_peak_cny: float
    report_retry_calls: int = 0

    @property
    def report_reuse_ratio(self) -> float:
        return len(self.reused_report_communities) / max(1, len(self.community_reports))


def build_community_report_prompt(
    community_row: dict,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    *,
    max_entities: int = 25,
    max_relationships: int = 35,
) -> str:
    """Compact GraphRAG-compatible JSON community report prompt (single call, no verifier tax)."""
    eids = set(_as_str_list(community_row.get("entity_ids")))
    rids = set(_as_str_list(community_row.get("relationship_ids")))

    ent_sub = entities[entities["id"].isin(eids)].sort_values(by="degree", ascending=False).head(max_entities)
    rel_sub = relationships[relationships["id"].isin(rids)].sort_values(by="weight", ascending=False).head(max_relationships)

    ent_items = [
        {
            "id": int(r["human_readable_id"]),
            "title": str(r["title"]),
            "type": str(r.get("type") or ""),
            "description": str(r.get("description") or "")[:300],
        }
        for _, r in ent_sub.iterrows()
    ]
    rel_items = [
        {
            "id": int(r["human_readable_id"]),
            "source": str(r["source"]),
            "target": str(r["target"]),
            "description": str(r.get("description") or "")[:240],
        }
        for _, r in rel_sub.iterrows()
    ]
    payload = {
        "community_id": int(community_row["community"]),
        "level": int(community_row["level"]),
        "entities": ent_items,
        "relationships": rel_items,
    }
    return (
        "你是 GraphRAG 社区报告生成器。仅根据下方 JSON 中的 entities 与 relationships 生成简洁准确的中文社区报告。\n"
        "禁止编造未出现在输入中的标准号、数值或实体；每条 finding 末尾用 [Data: Entities (...); Relationships (...)] 标注所用 ID。\n"
        "只返回严格 JSON 对象：{\"title\":\"...\",\"summary\":\"...\",\"rating\":5.0,\"rating_explanation\":\"...\","
        "\"findings\":[{\"summary\":\"...\",\"explanation\":\"...\"}]}。\n"
        + json.dumps(payload, ensure_ascii=False, sort_keys=True)
    )


def _format_full_content(obj: dict) -> str:
    lines = [f"# {obj['title']}", "", obj["summary"], ""]
    for f in obj.get("findings") or ():
        lines.append(f"## {f['summary']}")
        lines.append("")
        lines.append(f["explanation"])
        lines.append("")
    return "\n".join(lines).strip()


def _parse_report_json(raw_text: str | None) -> dict | None:
    if not raw_text:
        return None
    cleaned = raw_text.strip()
    fence = re.match(r"^```(?:json)?\s*(.*?)\s*```$", cleaned, flags=re.DOTALL | re.IGNORECASE)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        obj = json.loads(cleaned, object_pairs_hook=_unique)
        if not isinstance(obj, dict):
            return None
        if not isinstance(obj.get("title"), str) or not isinstance(obj.get("summary"), str):
            return None
        findings = obj.get("findings")
        if not isinstance(findings, list) or not findings:
            return None
        clean_findings = []
        for f in findings:
            if isinstance(f, dict) and isinstance(f.get("summary"), str) and isinstance(f.get("explanation"), str):
                clean_findings.append({"summary": f["summary"].strip(), "explanation": f["explanation"].strip()})
        if not clean_findings:
            return None
        return {
            "title": obj["title"].strip(),
            "summary": obj["summary"].strip(),
            "rating": float(obj.get("rating") or obj.get("rank") or 5.0),
            "rating_explanation": str(obj.get("rating_explanation") or "").strip(),
            "findings": clean_findings,
        }
    except (TypeError, ValueError):
        return None


_JSON_REPAIR_SUFFIX = (
    "\n注意：上次输出未能解析为严格 JSON。请仅返回单个合法 JSON 对象，"
    "禁止输出 Markdown 代码块或任何额外解释，确保所有字符串中的双引号正确转义。"
)


def _generate_one_report(
    crow_dict: dict,
    entities: pd.DataFrame,
    relationships: pd.DataFrame,
    report_llm: ReportGeneratorLLM,
    *,
    max_report_retries: int,
    period: str,
) -> tuple[int, dict | None, int, int, int, int, float, int]:
    cid = int(crow_dict["community"])
    base_prompt = build_community_report_prompt(crow_dict, entities, relationships)
    calls = in_tok = out_tok = hit_tok = retry_calls = 0
    billed_cny = 0.0
    parsed = None

    for attempt in range(max(0, max_report_retries) + 1):
        prompt = base_prompt if attempt == 0 else (base_prompt + _JSON_REPAIR_SUFFIX)
        res = report_llm(prompt)
        called = int(res.provider_called)
        calls += called
        if attempt > 0:
            retry_calls += called
        in_tok += res.usage.get("input_tokens") or 0
        out_tok += res.usage.get("output_tokens") or 0
        hit_tok += res.usage.get("cache_hit_tokens") or 0
        billed_cny += float(res.usage.get("cost_cny") or 0.0)
        parsed = _parse_report_json(res.text) if not res.error else None
        if parsed is not None:
            break
        if not res.provider_called:
            # Budget/call cap reached; do not spin retries.
            break

    if parsed is None:
        return cid, None, calls, in_tok, out_tok, hit_tok, billed_cny, retry_calls

    full_content = _format_full_content(parsed)
    row = {
        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"pglr-report:{cid}:{len(full_content)}")),
        "human_readable_id": cid,
        "community": cid,
        "level": int(crow_dict["level"]),
        "parent": int(crow_dict["parent"]),
        "children": list(crow_dict["children"]),
        "title": parsed["title"],
        "summary": parsed["summary"],
        "full_content": full_content,
        "rank": parsed["rating"],
        "rating_explanation": parsed["rating_explanation"],
        "findings": parsed["findings"],
        "full_content_json": json.dumps(parsed, ensure_ascii=False, indent=2),
        "period": period,
        "size": int(crow_dict["size"]),
    }
    return cid, row, calls, in_tok, out_tok, hit_tok, billed_cny, retry_calls


def update_community_reports_selectively(
    old_reports: pd.DataFrame,
    community_result: CommunityImpactResult,
    graph: GraphUpdateResult,
    report_llm: ReportGeneratorLLM,
    *,
    period: str = "2026-12-02",
    repair_missing_untouched: bool = False,
    selective_reuse: bool = True,
    max_report_retries: int = 1,
    max_workers: int = 1,
) -> ReportUpdateResult:
    """Zero-LLM reuse for ALL untouched communities; selective single-call generation ONLY for changed/new ones."""
    old_by_cid = {int(r["community"]): r.to_dict() for _, r in old_reports.iterrows()} if not old_reports.empty else {}
    untouched_set = set(community_result.untouched_community_ids) if selective_reuse else set()

    rows_by_cid: dict[int, dict] = {}
    reused: list[int] = []
    regenerated: list[int] = []
    failed: list[int] = []
    to_generate: list[dict] = []

    calls = in_tok = out_tok = hit_tok = retry_calls = 0
    billed_cny = 0.0

    for _, crow in community_result.communities.iterrows():
        cid = int(crow["community"])
        # 1. UNTOUCHED COMMUNITY -> 0 LLM CALLS, 100% EXACT REPORT REUSE!
        if cid in untouched_set:
            if cid in old_by_cid:
                reused.append(cid)
                rec = dict(old_by_cid[cid])
                rec["parent"] = int(crow["parent"])
                rec["children"] = list(crow["children"])
                rec["size"] = int(crow["size"])
                rows_by_cid[cid] = rec
                continue
            if not repair_missing_untouched:
                continue
        to_generate.append(crow.to_dict())

    # 2. AFFECTED / NEW COMMUNITIES -> Single-call (+ optional controlled 1-retry) report generation!
    gen_results = []
    if max_workers > 1 and len(to_generate) > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futures = [
                pool.submit(
                    _generate_one_report,
                    cdict,
                    graph.entities,
                    graph.relationships,
                    report_llm,
                    max_report_retries=max_report_retries,
                    period=period,
                )
                for cdict in to_generate
            ]
            for fut in futures:
                gen_results.append(fut.result())
    else:
        for cdict in to_generate:
            gen_results.append(
                _generate_one_report(
                    cdict,
                    graph.entities,
                    graph.relationships,
                    report_llm,
                    max_report_retries=max_report_retries,
                    period=period,
                )
            )

    for cid, row, c_calls, c_in, c_out, c_hit, c_billed, c_retries in gen_results:
        calls += c_calls
        in_tok += c_in
        out_tok += c_out
        hit_tok += c_hit
        billed_cny += c_billed
        retry_calls += c_retries
        if row is None:
            failed.append(cid)
        else:
            regenerated.append(cid)
            rows_by_cid[cid] = row

    rows = [rows_by_cid[cid] for cid in sorted(rows_by_cid)]
    deleted = sorted(set(old_by_cid) - set(reused))
    all_miss_peak = round((2 * in_tok + 8 * out_tok) / 1_000_000, 9)
    out_df = pd.DataFrame(rows) if rows else pd.DataFrame(columns=old_reports.columns)
    return ReportUpdateResult(
        community_reports=out_df,
        reused_report_communities=tuple(sorted(reused)),
        deleted_report_communities=tuple(deleted),
        regenerated_report_communities=tuple(sorted(regenerated)),
        failed_report_communities=tuple(sorted(failed)),
        report_calls=calls,
        report_input_tokens=in_tok,
        report_output_tokens=out_tok,
        report_cache_hit_tokens=hit_tok,
        report_billed_cny=round(billed_cny, 9),
        report_all_miss_peak_cny=all_miss_peak,
        report_retry_calls=retry_calls,
    )


_DATA_BLOCK_RE = re.compile(r"\[Data:\s*([^\]]+)\]", flags=re.IGNORECASE)
_ENT_REF_RE = re.compile(r"Entities\s*\(([^)]*)\)", flags=re.IGNORECASE)
_REL_REF_RE = re.compile(r"Relationships\s*\(([^)]*)\)", flags=re.IGNORECASE)
_INT_RE = re.compile(r"\d+")


def _extract_citation_ids(text: str) -> tuple[set[int], set[int]]:
    ent_ids: set[int] = set()
    rel_ids: set[int] = set()
    for block in _DATA_BLOCK_RE.findall(text or ""):
        for m in _ENT_REF_RE.findall(block):
            ent_ids.update(int(x) for x in _INT_RE.findall(m))
        for m in _REL_REF_RE.findall(block):
            rel_ids.update(int(x) for x in _INT_RE.findall(m))
    return ent_ids, rel_ids


def audit_reused_report_citations(
    old_entities: pd.DataFrame,
    old_relationships: pd.DataFrame,
    new_entities: pd.DataFrame,
    new_relationships: pd.DataFrame,
    new_reports: pd.DataFrame,
    reused_community_ids: tuple[int, ...] | list[int],
) -> dict[str, int]:
    """Verify every [Data: Entities (...); Relationships (...)] ID in reused reports still points to the same target."""
    if not reused_community_ids or new_reports.empty:
        return {
            "checked_reports": 0,
            "mismatched_reports": 0,
            "checked_refs": 0,
            "mismatched_refs": 0,
        }

    def _norm(s: str) -> str:
        return " ".join(str(s).strip().upper().split())

    old_ent_by_hrid = (
        {int(r["human_readable_id"]): _norm(r["title"]) for _, r in old_entities.iterrows()}
        if not old_entities.empty
        else {}
    )
    new_ent_by_hrid = (
        {int(r["human_readable_id"]): _norm(r["title"]) for _, r in new_entities.iterrows()}
        if not new_entities.empty
        else {}
    )
    old_rel_by_hrid = (
        {
            int(r["human_readable_id"]): (_norm(r["source"]), _norm(r["target"]))
            for _, r in old_relationships.iterrows()
        }
        if not old_relationships.empty
        else {}
    )
    new_rel_by_hrid = (
        {
            int(r["human_readable_id"]): (_norm(r["source"]), _norm(r["target"]))
            for _, r in new_relationships.iterrows()
        }
        if not new_relationships.empty
        else {}
    )

    reused_set = set(int(c) for c in reused_community_ids)
    checked_reports = mismatched_reports = checked_refs = mismatched_refs = 0
    for _, row in new_reports.iterrows():
        if int(row["community"]) not in reused_set:
            continue
        checked_reports += 1
        ent_refs, rel_refs = _extract_citation_ids(str(row.get("full_content") or ""))
        has_mismatch = False
        for eid in ent_refs:
            if eid in old_ent_by_hrid:
                checked_refs += 1
                if new_ent_by_hrid.get(eid) != old_ent_by_hrid[eid]:
                    mismatched_refs += 1
                    has_mismatch = True
        for rid in rel_refs:
            if rid in old_rel_by_hrid:
                checked_refs += 1
                if new_rel_by_hrid.get(rid) != old_rel_by_hrid[rid]:
                    mismatched_refs += 1
                    has_mismatch = True
        if has_mismatch:
            mismatched_reports += 1

    return {
        "checked_reports": checked_reports,
        "mismatched_reports": mismatched_reports,
        "checked_refs": checked_refs,
        "mismatched_refs": mismatched_refs,
    }
