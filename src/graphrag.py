"""
graphrag.py
-----------
The "GraphRAG" layer: instead of retrieving chunks of text (classic RAG),
we retrieve a *subgraph* around the entities relevant to the question,
serialize it to text, and ground an LLM answer in it - with every claim
traceable back to a node ID (DI-04, VER-02, ...) the way an auditor would
expect from a design control traceability matrix.

Pipeline:
  1. Entity linking  - find graph nodes whose text/id matches the question
                        (simple keyword overlap here; swap in embeddings
                        or Claude-based extraction for production use).
  2. Subgraph pull   - expand N hops out from matched nodes.
  3. Context build   - serialize the subgraph as structured text.
  4. Generation      - ask Claude to answer using ONLY that context,
                        citing node IDs.
"""

import os
import re
import json
from graph_store import GraphStore
from traceability import gap_analysis

try:
    import anthropic
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "for", "of", "to", "in",
    "on", "and", "or", "what", "which", "who", "how", "does", "do", "did",
    "has", "have", "had", "with", "that", "this", "there", "any", "exist",
    "exists", "evidence", "show", "me", "please", "pump", "device",
}


def _tokenize(text: str):
    return set(re.findall(r"[a-zA-Z0-9%]+", text.lower())) - STOPWORDS


def link_entities(store: GraphStore, question: str, top_k: int = 4):
    """Very lightweight lexical entity linking: score every node by token
    overlap with the question and return the top_k matches. This is the
    piece you'd most likely upgrade to embeddings in a real deployment."""
    q_tokens = _tokenize(question)
    scored = []
    for label in ["UserNeed", "DesignInput", "DesignOutput", "Verification",
                  "Validation", "Risk", "Standard"]:
        for node in store.all_nodes(label):
            haystack = " ".join(str(v) for v in node.values())
            n_tokens = _tokenize(haystack)
            overlap = len(q_tokens & n_tokens)
            if overlap > 0:
                scored.append((overlap, node))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [n for _, n in scored[:top_k]]


# --------------------------------------------------------------------- #
# Structured-query routing
# --------------------------------------------------------------------- #
# Aggregation / negation questions ("which X lack Y") are NOT a retrieval
# problem - no amount of embedding quality finds "the absence of an edge"
# via similarity search. They're a graph query. We detect the question
# shape and dispatch straight to the same structured queries that power
# the gap-analysis report, then feed the *result* into context alongside
# whatever entity-linked subgraph was also found.
# Order matters: more specific topic words (verif/valid/risk) are checked
# before the generic "design output" route, since "design outputs" appears
# as a substring of many verification-related questions too.
AGGREGATION_ROUTES = [
    (["verif"], ["lack", "no ", "missing", "without", "unverified", "not verif", "not been verif"],
     "design_outputs_without_verification", "DesignOutput"),
    (["valid"], ["lack", "no ", "missing", "without", "not valid", "not been valid"],
     "user_needs_without_validation", "UserNeed"),
    (["risk"], ["lack", "no ", "missing", "without", "unlinked", "not linked", "no documented"],
     "design_inputs_without_risk_link", "DesignInput"),
    (["realiz", "design output"], ["lack", "no ", "missing", "without", "not realiz", "not been realiz"],
     "design_inputs_without_output", "DesignInput"),
]


def route_structured_query(store: GraphStore, question: str):
    """Return (gap_key, matched_node_ids, label) if the question looks like
    an aggregation/negation query the graph can answer directly, else None."""
    q = question.lower()
    for topic_words, verb_words, gap_key, label in AGGREGATION_ROUTES:
        if any(t in q for t in topic_words) and any(v in q for v in verb_words):
            results = gap_analysis(store)
            ids = results[gap_key]
            return gap_key, ids, label
    return None


def retrieve_subgraph(store: GraphStore, question: str, hops: int = 2, top_k: int = 4):
    seeds = link_entities(store, question, top_k=top_k)
    subgraph_nodes = {}
    for seed in seeds:
        subgraph_nodes[seed["id"]] = seed
        for node, rels, direction in store.neighbors(seed["id"], hops=hops, direction="both"):
            subgraph_nodes[node["id"]] = node

    structured_hit = route_structured_query(store, question)
    if structured_hit:
        gap_key, ids, label = structured_hit
        for node_id in ids:
            node = store.get_node(node_id)
            if node:
                subgraph_nodes[node_id] = node

    return seeds, list(subgraph_nodes.values()), structured_hit


def format_context(seeds, subgraph_nodes, structured_hit=None) -> str:
    lines = []
    if structured_hit:
        gap_key, ids, label = structured_hit
        lines.append(f"Structured graph query result ({gap_key.replace('_', ' ')}):")
        if ids:
            lines.append(f"  -> {', '.join(ids)}  (these {label} nodes have NO outgoing edge of the relevant type)")
        else:
            lines.append(f"  -> none — every {label} node is fully linked; no gap found")
        lines.append("")

    if not seeds and not (structured_hit and structured_hit[1]):
        lines.append("(no matching nodes found in the traceability graph)")
        return "\n".join(lines)

    if seeds:
        lines.append("Seed entities matched to the question:")
        for s in seeds:
            lines.append(f"  - [{s.get('label', '?')}] {s['id']}: {_summarize(s)}")

    lines.append("\nRelated nodes retrieved from the graph (up to 2 hops away, plus any structured-query hits):")
    seed_ids = {s["id"] for s in seeds}
    for n in subgraph_nodes:
        if n["id"] in seed_ids:
            continue
        lines.append(f"  - [{n.get('label', '?')}] {n['id']}: {_summarize(n)}")
    return "\n".join(lines)


def _summarize(node: dict) -> str:
    parts = []
    for key in ["text", "hazard", "name", "description", "result", "date", "severity"]:
        if node.get(key):
            parts.append(f"{key}={node[key]}")
    return "; ".join(parts) if parts else "(no details)"


def answer_question(store: GraphStore, question: str, model: str = "claude-sonnet-4-6") -> dict:
    seeds, subgraph_nodes, structured_hit = retrieve_subgraph(store, question)
    context = format_context(seeds, subgraph_nodes, structured_hit)

    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        return {
            "question": question,
            "context": context,
            "answer": (
                "[No ANTHROPIC_API_KEY set - showing retrieved context only. "
                "Set the ANTHROPIC_API_KEY environment variable to enable "
                "grounded LLM answers.]"
            ),
        }

    client = anthropic.Anthropic()
    system_prompt = (
        "You are a design-control / regulatory-affairs assistant answering "
        "questions about a medical device traceability matrix (User Needs -> "
        "Design Inputs -> Design Outputs -> Verification, plus Validation and "
        "Risk Management per ISO 13485 / ISO 14971). Answer ONLY using the "
        "graph context provided below. Always cite node IDs (e.g. DI-02, "
        "VER-02) for every claim. If the context shows a gap (e.g. missing "
        "verification or validation), state that clearly as an open item "
        "rather than guessing. If the context doesn't contain the answer, say so."
    )
    user_msg = f"Graph context:\n{context}\n\nQuestion: {question}"

    resp = client.messages.create(
        model=model,
        max_tokens=600,
        system=system_prompt,
        messages=[{"role": "user", "content": user_msg}],
    )
    answer_text = "".join(block.text for block in resp.content if block.type == "text")
    return {"question": question, "context": context, "answer": answer_text}


if __name__ == "__main__":
    from ingest import main as ingest_main
    store = ingest_main()
    print()
    sample_questions = [
        "What verification evidence exists for the occlusion alarm requirement?",
        "Is the hardware watchdog design input fully verified?",
        "What user needs still lack validation evidence?",
    ]
    for q in sample_questions:
        result = answer_question(store, q)
        print(f"Q: {result['question']}")
        print(f"A: {result['answer']}\n")
        print("-" * 70)
