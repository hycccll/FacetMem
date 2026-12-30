# FacetMem

**Localize first, then rerank.** A research prototype for long-term memory retrieval that uses structured facet constraints and semantic leaf labels to build a small candidate set before fine-grained reranking.

[中文 README](README.md) · [Architecture](docs/architecture.md) · [Evaluation summary](docs/evaluation-summary.md) · [Schema v1](docs/schema-v1.md)

> Research prototype, not a production memory service. Public repo contains code, schemas, and experiment reports only — private conversations and memory text stay local.

## Results at a glance

Based on an independent Round2 set (12 answerable questions per dataset):

| | Work 300 memories | Life 337 WeChat messages |
|---|---:|---:|
| BM25 top1 | 1/12 | 0/12 |
| **FacetMem top1 / MRR** | **8/12 (66.7%) / .799** | **10/12 (83.3%) / .896** |
| **top-5 leaf-region coverage (any gold)** | **12/12** | **12/12** |

> 2026-12-30 correction: the old cross-encoder wrapper's batch-16 scores changed with batch composition; this table is recomputed with `batch_size=1`. The earlier headline numbers (9/12 .854, 8/12 .806) were batch-16 artifacts. BGE leaf-region coverage (12/12) is unaffected.

The top-5 region is not a standard top-5 document ranking: it is the union of all memories attached to the top-5 semantic leaf nodes (5.0 docs on Work; 13.6 messages on Life, 5.2 after `message_role=answer`).

## How it works

```text
query
  -> blind LLM query rewrite (schema v1): constraints + canonical leaf_candidates
  -> BGE-small-zh-v1.5: leaf_candidates × doc-topic leaves -> top5 leaves
  -> union of documents/messages attached to those leaves = candidate region
  -> rerank inside the region (cross-encoder; Life uses answer-role candidates + same-thread context)
  -> top1 evidence id + source text
```

The main finding is that **semantic leaf vectors are essential**: literal leaf matching only reached 7/12 (Work) and 6/12 (Life) top-5 leaf-region coverage, while leaf BGE reached 12/12 on both. Directly embedding the raw query also did much worse than rewriting it into canonical leaf candidates first.

## What was built

- **Query rewrite contract (schema v1)** — fixed typed fields: `time / role / domains / scene / entities / topic_terms / leaf_candidates / session / source`. Seed vocabularies and a JSON Schema are in the repo.
- **Semantic leaf localization** — BGE nearest-leaf matching, top-5 leaf region construction, and an evaluation harness over multiple datasets and ablations.
- **Reranking experiments** — BM25, BGE full text, cross-encoder, hybrid/RRF, leaf+term features; Life adds `message_role` (answer/context/ack) and same-thread neighbor context.
- **Time & abstention probes** — anchor gate/resolution/time-window experiments; evidence-sufficiency judging for unanswerable questions.
- **Label governance** — canonical leaf registry with aliases, definitions and a label-entry gate probe (Work 300 → 295; Life 151 → 140), with no retrieval regression.
- **Honest evaluation records** — including negative results: salience prior and time prior did not improve top1; a top1 score threshold cannot detect unanswerable questions.

## Key evaluation notes

- Round2 Work/Life are the more honest tests; old LLM-generated 300-question benchmark leaks literal words and is treated only as regression.
- Old ten-question set was used during development (not independent).
- Top1 "any gold" for multi-answer questions is not the same as finding all gold; multi-gold answers need evidence synthesis or topic/thread aggregation.
- No-answer behavior is still an open engineering problem; the evidence-judge experiment is small (30 questions) and not independently validated yet.

## Reproduce

Core package/tests need only Python ≥ 3.10:

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Analysis scripts additionally need `fastembed`, `onnxruntime`, `tokenizers`, `numpy` and local BGE/reranker models; see `pyproject.toml` optional extras. The research scripts contain local absolute paths from the experiment machine and are not turn-key reproducible without the private data. Metrics, protocols, scripts, and negative results are documented under `docs/`.

## Status and gaps

Implemented as a research prototype, with unit-tested core + offline evaluation scripts. Not done: database/API service, automated ingestion at scale, a fully validated answer synthesizer, layered query relaxation, a complete time-event graph, and production label governance. See the "还没完成" section of the [Chinese README](README.md) and [architecture](docs/architecture.md) for the gap list.

## License

[MIT](LICENSE)
