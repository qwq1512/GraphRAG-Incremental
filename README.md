# GraphRAG-Incremental

**English** · [简体中文](README.zh-CN.md)

Update a GraphRAG index when documents change. This fork of Microsoft GraphRAG 3.3.0 adds [a Python API](packages/graphrag/graphrag/api/incremental.py) for document replacement. The original `graphrag update` command is unchanged.

Suppose two manuals describe the same device. One manual lowers the temperature limit from 60°C to 55°C. Provenance-Guided Local Reconstruction (PGLR) tracks which text chunks support each entity and relationship. It withdraws the old chunk's contribution, extracts facts from the revised text, and keeps the evidence from the other manual. It then checks which communities and reports need updating.

## Quick start

Use a Python 3.11 virtual environment. The tests below use synthetic documents and mock model callbacks, so you can run them without an API key.

```bash
git clone https://github.com/qwq1512/GraphRAG-Incremental.git
cd GraphRAG-Incremental
python -m pip install -e ./packages/graphrag
python -m unittest discover -s tests/unit/indexing/update -p test_incremental.py -v
```

### Preview a document replacement

This example treats each line as a chunk. The filename changes, but the first line stays the same. The output `1 1` means the index can reuse one chunk and needs to extract facts from one new chunk.

```python
from graphrag.index.update.incremental.chunk_diff import compute_chunk_diff
from graphrag.api.incremental import empty_graphrag_tables

def by_line(text):
    return [(line, len(line.split())) for line in text.splitlines() if line]

empty = empty_graphrag_tables()
old = compute_chunk_diff(
    empty["documents"], empty["text_units"],
    {"manual-v1.txt": "Device A\nLimit 60 C"}, chunker=by_line,
)
diff = compute_chunk_diff(
    old.new_documents, old.new_text_units,
    {"manual-v2.txt": "Device A\nLimit 55 C"}, chunker=by_line,
)
print(diff.reused_chunk_count, len(diff.added_chunk_ids))  # 1 1
```

### Update an existing index

**Pass the complete corpus after the update.** Map each unique document title to its full text in `new_corpus`. PGLR treats any previous title missing from this mapping as a withdrawal. Keep the chunking rules consistent across runs to maximize reuse.

```python
from pathlib import Path
from graphrag.api.incremental import load_graphrag_tables, run_pglr_update

def update(corpus, extractor, report_llm):
    return run_pglr_update(
        load_graphrag_tables(Path("index-v1")),
        new_corpus=corpus,
        extractor=extractor,
        report_llm=report_llm,
        output_dir=Path("index-v2"),
    )
```

For a first build, pass `empty_graphrag_tables()` as the first argument to `run_pglr_update`. For an existing index, the input directory must contain six Parquet tables named `documents`, `text_units`, `entities`, `relationships`, `communities`, and `community_reports`.

Your application manages model credentials and supplies two callbacks.

- `extractor(text_unit_id, text)` returns a [ChunkExtractionOutput](packages/graphrag/graphrag/index/update/incremental/provenance_graph.py) with entities, relationships, and optional usage statistics.
- `report_llm(prompt)` returns a [ModelResult](packages/graphrag/graphrag/index/update/incremental/model_result.py) whose `text` field contains the report as a JSON string. See [`_mock_report_llm`](tests/unit/indexing/update/test_incremental.py) for the expected fields.

The [integration examples](tests/unit/indexing/update/test_incremental.py) cover two common cases.

- `test_same_title_replacement_after_parquet_roundtrip` reloads a two-document index from disk, edits one document under its existing title, and checks the shared entity's description and sources.
- `test_10_doc_single_replacement_achieves_high_token_savings_and_zero_stale` replaces one of ten synthetic documents and checks for stale evidence, report reuse, and planned vector changes.

## How updates work

| Stage | What happens |
| --- | --- |
| [Chunk comparison](packages/graphrag/graphrag/index/update/incremental/chunk_diff.py) | Normalize line endings, trim outer whitespace, and match chunks by content hash. Default windows span 1,200 tokens with a 100-token overlap. |
| [Graph update](packages/graphrag/graphrag/index/update/incremental/provenance_graph.py) | Remove retired sources from entities and relationships, then merge newly extracted facts. |
| [Community detection](packages/graphrag/graphrag/index/update/incremental/community_impact.py) | Run Leiden clustering in affected regions. Recluster the full graph when the fraction of affected communities exceeds `fallback_threshold` (default `0.65`). |
| [Report update](packages/graphrag/graphrag/index/update/incremental/report_updater.py) | Reuse eligible reports, regenerate the others, and check citations. |
| [Vector sync plan](packages/graphrag/graphrag/index/update/incremental/pipeline.py) | Identify text unit, entity, and report IDs to delete or embed. |

## Use the results

`result["tables"]` holds the six updated tables. Write them to a new directory and review `result["metrics"]["correctness"]`, including the failed report count, before switching to the new index. Usage metrics depend on the statistics your callbacks return.

`result["vector_sync"]` describes the pending vector changes. Your application must generate embeddings and apply the changes to its vector store. Saving the Parquet files alone leaves vector search unchanged.

---

## Microsoft GraphRAG upstream README

> [!WARNING]
> GraphRAG is a research project that explores the functional use of graphs to form a targeted context for question answering. Since our first release in July 2024 the capabilities of frontier models have changed dramatically, and our portfolio of research projects has diversified to match. This project is largely in maintenance mode, and won't be accepting new PRs or implementing new features. We'll perform bug fixes and dependency updates as appropriate, particularly to address CVEs as they arise.

👉 [Microsoft Research Blog Post](https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/)<br/>
👉 [Read the docs](https://microsoft.github.io/graphrag)<br/>
👉 [GraphRAG Arxiv](https://arxiv.org/pdf/2404.16130)

<div align="left">
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Version" src="https://img.shields.io/pypi/v/graphrag">
  </a>
  <a href="https://pypi.org/project/graphrag/">
    <img alt="PyPI - Downloads" src="https://img.shields.io/pypi/dm/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/issues">
    <img alt="GitHub Issues" src="https://img.shields.io/github/issues/microsoft/graphrag">
  </a>
  <a href="https://github.com/microsoft/graphrag/discussions">
    <img alt="GitHub Discussions" src="https://img.shields.io/github/discussions/microsoft/graphrag">
  </a>
</div>

## Overview

The GraphRAG project is a data pipeline and transformation suite that is designed to extract meaningful, structured data from unstructured text using the power of LLMs.

To learn more about GraphRAG and how it can be used to enhance your LLM's ability to reason about your private data, please visit the <a href="https://www.microsoft.com/en-us/research/blog/graphrag-unlocking-llm-discovery-on-narrative-private-data/" target="_blank">Microsoft Research Blog Post.</a>

## Quickstart

To get started with the GraphRAG system we recommend trying the [command line quickstart](https://microsoft.github.io/graphrag/get_started/).

## Repository Guidance

This repository presents a methodology for using knowledge graph memory structures to enhance LLM outputs. Please note that the provided code serves as a demonstration and is not an officially supported Microsoft offering.

⚠️ _Warning: GraphRAG indexing can be an expensive operation, please read all of the documentation to understand the process and costs involved, and start small._

## Diving Deeper

- To learn about our contribution guidelines, see [CONTRIBUTING.md](./CONTRIBUTING.md)
- To start developing _GraphRAG_, see [DEVELOPING.md](./DEVELOPING.md)
- Join the conversation and provide feedback in the [GitHub Discussions tab!](https://github.com/microsoft/graphrag/discussions)

## Prompt Tuning

Using _GraphRAG_ with your data out of the box may not yield the best possible results.
We strongly recommend to fine-tune your prompts following the [Prompt Tuning Guide](https://microsoft.github.io/graphrag/prompt_tuning/overview/) in our documentation.

## Versioning

Please see the [breaking changes](./breaking-changes.md) document for notes on our approach to versioning the project.

_Always run `graphrag init --root [path] --force` between minor version bumps to ensure you have the latest config format. Run the provided migration notebook between major version bumps if you want to avoid re-indexing prior datasets. Note that this will overwrite your configuration and prompts, so back them up if necessary._

## Responsible AI FAQ

See [RAI_TRANSPARENCY.md](./RAI_TRANSPARENCY.md)

- [What is GraphRAG?](./RAI_TRANSPARENCY.md#what-is-graphrag)
- [What can GraphRAG do?](./RAI_TRANSPARENCY.md#what-can-graphrag-do)
- [What are GraphRAG’s intended use(s)?](./RAI_TRANSPARENCY.md#what-are-graphrags-intended-uses)
- [How was GraphRAG evaluated? What metrics are used to measure performance?](./RAI_TRANSPARENCY.md#how-was-graphrag-evaluated-what-metrics-are-used-to-measure-performance)
- [What are the limitations of GraphRAG? How can users minimize the impact of GraphRAG’s limitations when using the system?](./RAI_TRANSPARENCY.md#what-are-the-limitations-of-graphrag-how-can-users-minimize-the-impact-of-graphrags-limitations-when-using-the-system)
- [What operational factors and settings allow for effective and responsible use of GraphRAG?](./RAI_TRANSPARENCY.md#what-operational-factors-and-settings-allow-for-effective-and-responsible-use-of-graphrag)

## Trademarks

This project may contain trademarks or logos for projects, products, or services. Authorized use of Microsoft
trademarks or logos is subject to and must follow
[Microsoft's Trademark & Brand Guidelines](https://www.microsoft.com/en-us/legal/intellectualproperty/trademarks/usage/general).
Use of Microsoft trademarks or logos in modified versions of this project must not cause confusion or imply Microsoft sponsorship.
Any use of third-party trademarks or logos are subject to those third-party's policies.

## Privacy

[Microsoft Privacy Statement](https://privacy.microsoft.com/en-us/privacystatement)
