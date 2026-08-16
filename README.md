# GraphRAG Demo — Medical Device Design Control Traceability

A small, runnable demo showing how a GraphRAG pipeline can sit on top of a
medical device **Design History File (DHF) traceability matrix** — the
User Needs → Design Inputs → Design Outputs → Verification → Validation
chain required under **ISO 13485** / **21 CFR 820.30**, with **ISO 14971**
risk linkage woven in. Modeled loosely on an infusion-pump-class device
(the kind of product line a client like Terumo would maintain a DHF for),
using entirely fictitious sample data.

## Why a graph (and GraphRAG) here

A traceability matrix *is* a graph: every row is really a chain of edges
(need → input → output → verification). Once it's a graph instead of a
spreadsheet, you get two things for free:

1. **Gap analysis as a query**, not a manual spreadsheet audit — "which
   design outputs have no verification record?" is one Cypher/graph query.
2. **GraphRAG Q&A** — instead of retrieving arbitrary text chunks (as in
   classic RAG), you retrieve the actual *subgraph* around the entities in
   a question, so every answer can cite real node IDs (`DI-08`, `VER-02`, …)
   and explicitly say when evidence is missing, rather than hallucinating it.

## Project layout

```
data/traceability_data.json   Sample DHF data (needs, inputs, outputs, V&V, risks, standards)
src/graph_store.py            Neo4j / in-memory NetworkX backend (auto-selected)
src/ingest.py                 Loads the JSON into the graph per the design-control schema
src/traceability.py           Builds the flat matrix + runs completeness/gap checks
src/graphrag.py               Entity linking + structured-query router -> subgraph retrieval -> Claude-grounded Q&A
src/naive_rag.py              Flat TF-IDF baseline + no-retrieval baseline, for comparison
eval/eval_set.json            12-question ground-truth eval set (expected supporting node IDs per question)
benchmark.py                  Compares flat RAG and GraphRAG with retrieval metrics and RAGAS
run_demo.py                   End-to-end CLI demo
notebook/demo.ipynb           Same walkthrough, interactive, including the benchmark
```

## Graph schema

```
(:UserNeed)      -[:DERIVES_TO]->     (:DesignInput)
(:DesignInput)   -[:REALIZED_BY]->    (:DesignOutput)
(:DesignOutput)  -[:VERIFIED_BY]->    (:Verification)
(:UserNeed)      -[:VALIDATED_BY]->   (:Validation)
(:DesignInput)   -[:MITIGATES]->      (:Risk)
(:DesignInput)   -[:COMPLIES_WITH]->  (:Standard)
```

## Quickstart

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Runs immediately with an in-memory graph, no server needed:
python run_demo.py

# Or step through it interactively:
jupyter notebook notebook/demo.ipynb
```

By default there's no Neo4j server and no API key, so the demo builds the
graph in-memory (NetworkX) and prints exactly what context *would* be sent
to Claude for each question. Set two things to make it "real":

```bash
export ANTHROPIC_API_KEY=sk-ant-...            # enables grounded, cited LLM answers

# Optional — point at a real Neo4j instance instead of in-memory:
export NEO4J_URI=bolt://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=your_password
```

No other code changes are needed — `graph_store.py` picks the backend
based on which env vars are set.

## What the demo shows

1. **Ingest** ~50 sample DHF nodes (needs, inputs, outputs, verifications,
   validations, risks, standards) into the graph.
2. **Traceability matrix** — the graph walked back into the familiar flat
   table, generated instead of hand-maintained.
3. **Gap analysis** — design outputs with no verification, user needs with
   no validation, design inputs with no linked risk control — the sample
   data has a few intentional gaps so you can see this catch them.
4. **GraphRAG Q&A** — ask things like *"Is the hardware watchdog design
   input fully verified?"* and get an answer grounded in the retrieved
   subgraph, citing node IDs, that correctly flags the gap rather than
   guessing.

## Evaluation with RAGAS

```bash
python benchmark.py --skip-ragas
ANTHROPIC_API_KEY=sk-ant-... python benchmark.py
```

The 12-question evaluation set compares flat TF-IDF RAG with GraphRAG at two layers:

- Deterministic retrieval recall and precision against expected supporting node IDs. This runs offline.
- RAGAS faithfulness, context precision, and context recall against curated reference answers. This uses Claude as the judge and requires `ANTHROPIC_API_KEY`.

The script writes `benchmark_results.csv` for retrieval diagnostics. A full run also writes `ragas_summary.csv`, `ragas_naive_rag_results.csv`, and `ragas_graphrag_results.csv`. Use `--model` and `--judge-model` to separate the answer generator from the evaluator; using different models is preferable for a serious experiment.

| Pipeline | What it does |
|---|---|
| `naive_rag` | Retrieves five independent node chunks with TF-IDF, without graph relationships. |
| `graphrag` | Retrieves a two-hop entity-linked subgraph and routes absence/aggregation questions to structured graph queries. |

RAGAS assesses the generated answer and supplied context. The deterministic ID metrics remain alongside it because they expose retrieval failures directly and do not depend on an LLM judge.
## Extending this into something closer to production

- **Real DHF documents**: replace `data/traceability_data.json` with data
  extracted from actual URS/DHF/risk file documents (PDF/Word) — an LLM
  extraction step ahead of `ingest.py` is the natural next step.
- **Better entity linking**: `graphrag.py` currently uses keyword overlap
  for entity linking; swap in embedding search once the graph is large
  enough that keyword collisions become a problem.
- **Neo4j in production**: the demo already targets the real `neo4j`
  Python driver — just set the connection env vars.
- **Audit trail**: log every question, retrieved subgraph, and generated
  answer — useful both for QA of the tool itself and for eventual 21 CFR
  Part 11 considerations if this were used in a regulated workflow.

## Note on the sample data

All entities (`UN-`, `DI-`, `DO-`, `VER-`, `VAL-`, `RISK-`, `STD-`) are
fictitious, generated for this demo. No real client data, device
specifications, or Terumo product information is included anywhere in
this repository.

