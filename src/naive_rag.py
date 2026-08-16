"""
naive_rag.py
------------
The baseline GraphRAG should be benchmarked against: classic "flatten
everything into chunks, embed/vectorize, retrieve top-k by similarity"
RAG, with NO awareness of the relationships between chunks.

This is deliberately built the way most teams' first RAG pass over a DHF
would look: every node's text becomes an independent chunk, indexed with
TF-IDF (swap for a real embedding model in production - the retrieval
*mechanism* isn't the point of this comparison, the *structure-blindness*
is). It uses the same generation prompt style as graphrag.py so the only
variable being tested is retrieval strategy, not prompt engineering.
"""

import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

try:
    import anthropic
    _HAS_ANTHROPIC = True
except ImportError:
    _HAS_ANTHROPIC = False

from graph_store import GraphStore


def _flatten_nodes(store: GraphStore):
    """Every node becomes one independent text chunk - no edges, no
    relationships, no notion that DI-08 and DO-08 are connected."""
    chunks = []
    for label in ["UserNeed", "DesignInput", "DesignOutput", "Verification",
                  "Validation", "Risk", "Standard"]:
        for node in store.all_nodes(label):
            text_parts = [f"[{label} {node['id']}]"]
            for key in ["text", "hazard", "name", "description", "result", "date", "severity"]:
                if node.get(key):
                    text_parts.append(f"{key}: {node[key]}")
            chunks.append({"id": node["id"], "label": label, "chunk_text": " ".join(text_parts)})
    return chunks


def retrieve_naive(store: GraphStore, question: str, top_k: int = 5):
    chunks = _flatten_nodes(store)
    corpus = [c["chunk_text"] for c in chunks]
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(corpus + [question])
    sims = cosine_similarity(matrix[-1], matrix[:-1]).flatten()
    ranked = sorted(zip(sims, chunks), key=lambda x: x[0], reverse=True)
    top = [c for score, c in ranked[:top_k] if score > 0]
    return top


def format_naive_context(top_chunks) -> str:
    if not top_chunks:
        return "(no matching chunks found)"
    return "\n".join(f"  - {c['chunk_text']}" for c in top_chunks)


def answer_question_naive(store: GraphStore, question: str, model: str = "claude-sonnet-4-6", top_k: int = 5) -> dict:
    top_chunks = retrieve_naive(store, question, top_k=top_k)
    context = format_naive_context(top_chunks)
    retrieved_ids = [c["id"] for c in top_chunks]

    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        return {
            "question": question, "context": context, "retrieved_ids": retrieved_ids,
            "answer": "[No ANTHROPIC_API_KEY set - showing retrieved context only.]",
        }

    client = anthropic.Anthropic()
    system_prompt = (
        "You are a design-control / regulatory-affairs assistant answering "
        "questions about a medical device traceability matrix. Answer ONLY "
        "using the retrieved text chunks provided below. Always cite node "
        "IDs (e.g. DI-02, VER-02) for every claim. If the chunks don't "
        "contain the answer, say so rather than guessing."
    )
    user_msg = f"Retrieved chunks (top {top_k} by text similarity to the question):\n{context}\n\nQuestion: {question}"

    resp = client.messages.create(
        model=model, max_tokens=600, system=system_prompt,
        messages=[{"role": "user", "content": user_msg}],
    )
    answer_text = "".join(block.text for block in resp.content if block.type == "text")
    return {"question": question, "context": context, "retrieved_ids": retrieved_ids, "answer": answer_text}


def answer_question_no_retrieval(question: str, model: str = "claude-sonnet-4-6") -> dict:
    """Zero-context baseline: what does the model do with no retrieval at all?
    Useful to show how much either RAG approach is actually contributing."""
    if not _HAS_ANTHROPIC or not os.environ.get("ANTHROPIC_API_KEY"):
        return {"question": question, "retrieved_ids": [],
                "answer": "[No ANTHROPIC_API_KEY set.]"}

    client = anthropic.Anthropic()
    system_prompt = (
        "You are a design-control / regulatory-affairs assistant for a "
        "medical device. Answer the question as best you can. If you don't "
        "have specific information, say so rather than guessing."
    )
    resp = client.messages.create(
        model=model, max_tokens=600, system=system_prompt,
        messages=[{"role": "user", "content": question}],
    )
    answer_text = "".join(block.text for block in resp.content if block.type == "text")
    return {"question": question, "retrieved_ids": [], "answer": answer_text}
