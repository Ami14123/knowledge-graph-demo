"""Evaluate flat RAG and GraphRAG with deterministic retrieval checks and RAGAS."""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))

from graphrag import answer_question as answer_graphrag, retrieve_subgraph, format_context
from ingest import main as build_graph
from naive_rag import answer_question_naive, format_naive_context, retrieve_naive

EVAL_PATH = ROOT / "eval" / "eval_set.json"

REFERENCE_ANSWERS = {
    "Q1": "DI-03 requires the pump to detect air bubbles of at least 50 microliters and stop infusion within 1 second.",
    "Q2": "DI-05 requires at least 8 hours of continuous operation on battery at a 25 mL/h infusion rate.",
    "Q3": "DI-01 mitigates RISK-01. Its implementation is DO-01, and VER-01 records a passing verification result.",
    "Q4": "DI-07 is governed by STD-03. It is realized by DO-07 and has passing verification evidence in VER-07.",
    "Q5": "DI-08 is realized by DO-08, but DO-08 has no verification record, so it is not verified.",
    "Q6": "No validation evidence is linked to UN-06, so the software reliability user need remains unvalidated.",
    "Q7": "UN-06 and UN-08 currently lack validation evidence.",
    "Q8": "DO-08 is the only design output with no verification record.",
    "Q9": "DI-03 is realized by DO-03 and verified by passing VER-03. DI-08 is realized by DO-08, which has no verification record.",
    "Q10": "RISK-03 concerns air embolism from undetected air in the infusion line and has Critical severity.",
    "Q11": "DI-09 has no risk link, so no associated risk is documented in this graph.",
    "Q12": "DI-06 derives from UN-05. Clinical validation VAL-05 validated that user need with a passing result.",
}


def load_eval_set():
    with EVAL_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def retrieval_scores(retrieved, expected):
    retrieved, expected = set(retrieved), set(expected)
    return {
        "retrieval_recall": len(retrieved & expected) / len(expected),
        "retrieval_precision": len(retrieved & expected) / len(retrieved) if retrieved else 0.0,
    }


def collect_samples(store, model):
    """Run both systems once and retain exactly the contexts sent to the LLM."""
    generated = bool(os.environ.get("ANTHROPIC_API_KEY"))
    rows, ragas_samples = [], {"naive_rag": [], "graphrag": []}

    for item in load_eval_set():
        question, expected = item["question"], item["expected_node_ids"]

        chunks = retrieve_naive(store, question, top_k=5)
        naive_context = format_naive_context(chunks)
        naive_answer = answer_question_naive(store, question, model=model, top_k=5)["answer"]

        seeds, nodes, structured = retrieve_subgraph(store, question, hops=2, top_k=4)
        graph_context = format_context(seeds, nodes, structured)
        graph_answer = answer_graphrag(store, question, model=model)["answer"]

        variants = [
            ("naive_rag", [c["id"] for c in chunks], naive_context, naive_answer),
            ("graphrag", [n["id"] for n in nodes], graph_context, graph_answer),
        ]
        for pipeline, ids, context, answer in variants:
            rows.append({
                "id": item["id"], "type": item["type"], "pipeline": pipeline,
                "n_retrieved": len(ids), **retrieval_scores(ids, expected),
            })
            if generated:
                reference = REFERENCE_ANSWERS[item["id"]]
                ragas_samples[pipeline].append({
                    "user_input": question,
                    "response": answer,
                    "retrieved_contexts": [context],
                    "reference": reference,
                    "reference_contexts": [reference],
                })
    return pd.DataFrame(rows), ragas_samples


def run_ragas(samples, judge_model):
    """Use RAGAS metrics that can all share an Anthropic LLM judge."""
    try:
        from langchain_anthropic import ChatAnthropic
        from ragas import EvaluationDataset, evaluate
        from ragas.llms import LangchainLLMWrapper
        from ragas.metrics import Faithfulness, LLMContextPrecisionWithReference, LLMContextRecall
    except ImportError as exc:
        raise SystemExit("RAGAS dependencies are missing. Run: pip install -r requirements.txt") from exc

    dataset = EvaluationDataset.from_list(samples)
    judge = LangchainLLMWrapper(ChatAnthropic(model=judge_model, temperature=0))
    metrics = [
        Faithfulness(llm=judge),
        LLMContextPrecisionWithReference(llm=judge),
        LLMContextRecall(llm=judge),
    ]
    return evaluate(dataset=dataset, metrics=metrics, show_progress=True).to_pandas()


def main():
    parser = argparse.ArgumentParser(description="Evaluate GraphRAG with RAGAS")
    parser.add_argument("--model", default="claude-sonnet-4-6", help="answer-generation model")
    parser.add_argument("--judge-model", default="claude-sonnet-4-6", help="RAGAS judge model")
    parser.add_argument("--skip-ragas", action="store_true", help="run retrieval metrics only")
    args = parser.parse_args()

    store = build_graph()
    try:
        retrieval_df, samples = collect_samples(store, args.model)
    finally:
        store.close()

    retrieval_df.to_csv(ROOT / "benchmark_results.csv", index=False)
    print("\nDeterministic retrieval metrics")
    print(retrieval_df.groupby("pipeline")[["retrieval_recall", "retrieval_precision"]].mean().round(3))
    print("\nRecall by question type")
    print(retrieval_df.pivot_table(index="type", columns="pipeline", values="retrieval_recall").round(3))

    if args.skip_ragas or not os.environ.get("ANTHROPIC_API_KEY"):
        reason = "--skip-ragas was supplied" if args.skip_ragas else "ANTHROPIC_API_KEY is not set"
        print(f"\nRAGAS skipped: {reason}.")
        print("Set ANTHROPIC_API_KEY and rerun to score faithfulness and context quality.")
        return

    summaries = []
    for pipeline, pipeline_samples in samples.items():
        scored = run_ragas(pipeline_samples, args.judge_model)
        scored.insert(0, "pipeline", pipeline)
        scored.to_csv(ROOT / f"ragas_{pipeline}_results.csv", index=False)
        summaries.append({"pipeline": pipeline, **scored.select_dtypes("number").mean().to_dict()})

    summary = pd.DataFrame(summaries)
    summary.to_csv(ROOT / "ragas_summary.csv", index=False)
    print("\nRAGAS mean scores")
    print(summary.set_index("pipeline").round(3))
    print("\nWrote benchmark_results.csv, ragas_summary.csv, and per-pipeline RAGAS results.")


if __name__ == "__main__":
    main()
