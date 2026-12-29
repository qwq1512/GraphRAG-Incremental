# GraphRAG-Incremental

**为 GraphRAG 索引增量更新文档、知识图谱和社区报告。** PGLR（Provenance-Guided Local Reconstruction）按文本块追踪实体和关系的来源，让文档换版时可以撤回旧证据、复用未变内容，并保留其他文档仍然支持的知识。

例如，两份手册都提到同一台设备，其中一份把温度上限从 60°C 改为 55°C。更新时，PGLR 只对新增或改写的文本块做抽取。旧块对设备的贡献会被撤回，另一份手册提供的证据仍然保留。社区和报告是否需要重建，取决于这些变化影响了图中的哪些节点。

## 快速开始

本 fork 基于 Microsoft GraphRAG 3.3.0，新增 Python API `graphrag.api.incremental`，原有 `graphrag update` 命令保持不变。建议使用 Python 3.11。在虚拟环境中进入仓库根目录，安装依赖并运行测试。下面的增量测试使用合成文档和模拟回调，无需 API Key。

```bash
git clone https://github.com/qwq1512/GraphRAG-Incremental.git
cd GraphRAG-Incremental
python -m pip install -e ./packages/graphrag
python -m unittest discover -s tests/unit/indexing/update -p test_incremental.py -v
```

### 查看换版后需要重新抽取的文本块

下面的示例把每行当作一个文本块。手册换了文件名，第二行的温度上限也变了。运行后可看到第一行仍能复用。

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

### 更新已有索引

**传入更新后的完整文档集合。** `new_corpus` 的键是唯一文档标题，值是全文。省略的旧标题会被视为撤回。保持前后两次的分块规则一致，有助于复用未变文本。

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

首次建图可以用 `empty_graphrag_tables()` 作为输入。已有索引需提供六张 Parquet 表，分别为 `documents`、`text_units`、`entities`、`relationships`、`communities` 和 `community_reports`。

调用方提供两个回调，模型服务和凭据由调用方管理。

- `extractor(text_unit_id, text)` 返回 [ChunkExtractionOutput](packages/graphrag/graphrag/index/update/incremental/provenance_graph.py)，包含实体、关系和可选的调用统计。
- `report_llm(prompt)` 返回 [ModelResult](packages/graphrag/graphrag/index/update/incremental/model_result.py)，其中 `text` 为报告 JSON 字符串。字段示例见 [测试中的 _mock_report_llm](tests/unit/indexing/update/test_incremental.py)。

同名换版示例见 `test_same_title_replacement_after_parquet_roundtrip`。它将两份文档的索引写入 Parquet，重新加载后只修改一份文档，检查共享实体的描述和来源。完整的换版示例见同一测试文件中的 `test_10_doc_single_replacement_achieves_high_token_savings_and_zero_stale`。它构建十份模拟文档，替换其中一份，并检查旧证据、报告复用和向量同步计划。

## 更新流程

| 步骤 | 处理方式 |
| --- | --- |
| [文本差分](packages/graphrag/graphrag/index/update/incremental/chunk_diff.py) | 统一换行符并去掉首尾空白，按内容哈希匹配文本块。默认使用 1200 token 的窗口，重叠 100 token。 |
| [图谱更新](packages/graphrag/graphrag/index/update/incremental/provenance_graph.py) | 按来源调整实体和关系的支持集合，合并新抽取结果。 |
| [社区更新](packages/graphrag/graphrag/index/update/incremental/community_impact.py) | 在受影响区域运行 Leiden 聚类。受影响社区比例超过 `fallback_threshold`（默认 0.65）时，改为全图重新聚类。 |
| [报告更新](packages/graphrag/graphrag/index/update/incremental/report_updater.py) | 复用符合条件的报告，对需要更新的社区生成报告并校验引用。 |
| [向量同步](packages/graphrag/graphrag/index/update/incremental/pipeline.py) | 列出文本块、实体和报告中需要删除或重新嵌入的 ID。 |

## 使用更新结果

`result["tables"]` 包含更新后的六张表。建议先写入新目录，检查 `result["metrics"]["correctness"]` 中的报告失败数等指标，再切换线上索引。模型用量统计依赖回调返回的数据。

`result["vector_sync"]` 是同步计划。调用方需要据此计算嵌入并写入自己的向量库。仅保存 Parquet 文件不会更新向量检索结果。

---

## Upstream README · Microsoft GraphRAG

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
