#!/usr/bin/env python3
"""One-command GraphRAG proof of concept."""

import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from graphrag import answer_question, format_context, retrieve_subgraph
from ingest import main as build_graph
from naive_rag import retrieve_naive
from traceability import gap_analysis

ARCHITECTURE = """
JSON traceability data
        |
        v
NetworkX / Neo4j knowledge graph
        |
        +--> entity linking --> 2-hop subgraph retrieval --+
        |                                                   |
        +--> structured gap query --------------------------+--> grounded answer
                                                            |
Evaluation: expected node IDs + RAGAS faithfulness/context metrics
"""


def main():
    print("=" * 72)
    print("GRAPHRAG DESIGN-CONTROL PROOF OF CONCEPT")
    print("=" * 72)
    print(ARCHITECTURE)

    store = build_graph()
    try:
        print("\n1) GRAPH-BASED GAP ANALYSIS")
        for name, ids in gap_analysis(store).items():
            print(f"   {name.replace('_', ' ')}: {', '.join(ids) if ids else 'none'}")

        question = "Has the design output for hardware watchdog DI-08 been verified?"
        print("\n2) EXAMPLE QUESTION")
        print(f"   {question}")

        seeds, nodes, structured = retrieve_subgraph(store, question)
        print("\n3) RETRIEVED GRAPH EVIDENCE")
        print(format_context(seeds, nodes, structured))

        result = answer_question(store, question)
        print("\n4) GROUNDED ANSWER")
        if os.environ.get("ANTHROPIC_API_KEY"):
            print(result["answer"])
        else:
            missing = "DO-08" in gap_analysis(store)["design_outputs_without_verification"]
            answer = (
                "No. DI-08 is realized by DO-08, and the graph query shows "
                "DO-08 has no VERIFIED_BY edge. Verification is an open gap."
                if missing else "The retrieved graph does not contain enough evidence."
            )
            print(answer)
            print("   [Deterministic fallback; set ANTHROPIC_API_KEY for an LLM-generated answer.]")

        naive_ids = [c["id"] for c in retrieve_naive(store, question, top_k=5)]
        graph_ids = [n["id"] for n in nodes]
        expected = {"DI-08", "DO-08"}
        print("\n5) TINY BASELINE CHECK")
        print(f"   Expected evidence: {sorted(expected)}")
        print(f"   Flat RAG retrieved: {naive_ids}")
        print(f"   GraphRAG retrieved required evidence: {expected.issubset(graph_ids)}")

        print("\n6) EVALUATION")
        print("   python benchmark.py --skip-ragas   # offline retrieval metrics")
        print("   python benchmark.py                # RAGAS with ANTHROPIC_API_KEY")
    finally:
        store.close()


if __name__ == "__main__":
    main()


