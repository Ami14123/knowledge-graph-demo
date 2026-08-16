# Design Control GraphRAG & Evaluation — Complete Demo Guide

This guide presents a complete setup for a **Design Control GraphRAG and Evaluation system**. It combines a knowledge graph for retrieving traceability chains, RAGAS-based answer evaluation, and Cypher queries for checking data integrity.

## Demo Architecture

```mermaid
flowchart LR
    A["5 design-control records"] --> B["Neo4j traceability graph"]
    B --> C["Vector and Cypher retrieval"]
    C --> D["LLM answer with supporting evidence"]
    D --> E["RAGAS evaluation"]
    B --> F["Traceability gap analysis"]
```

## 1. Design-Control Records

| ID | Type | Content |
|---|---|---|
| DI-001 | Design Input | The device shall generate an alarm when the temperature exceeds 40°C. |
| RISK-001 | Risk | Excessive temperature may harm the user. |
| DO-001 | Design Output | Temperature sensor and alarm-control logic. |
| VER-001 | Verification | Test the device at 41°C and confirm that the alarm activates within two seconds. |
| RESULT-001 | Test Result | Test passed; the alarm activated in 1.4 seconds. |

## 2. Create the Neo4j Graph

Run the following Cypher in Neo4j Browser or Neo4j Aura. It creates the ID constraint, nodes, and traceability relationships.

```cypher
CREATE CONSTRAINT design_item_id IF NOT EXISTS
FOR (item:DesignItem) REQUIRE item.id IS UNIQUE;

MERGE (di:DesignItem:DesignInput {
  id: 'DI-001',
  text: 'The device shall generate an alarm when temperature exceeds 40°C'
})
MERGE (risk:DesignItem:Risk {
  id: 'RISK-001',
  text: 'Excessive temperature may harm the user'
})
MERGE (output:DesignItem:DesignOutput {
  id: 'DO-001',
  text: 'Temperature sensor and alarm control logic'
})
MERGE (verification:DesignItem:Verification {
  id: 'VER-001',
  text: 'Test at 41°C and confirm the alarm activates within two seconds'
})
MERGE (result:DesignItem:TestResult {
  id: 'RESULT-001',
  text: 'Test passed; alarm activated in 1.4 seconds'
})

MERGE (di)-[:ADDRESSES]->(risk)
MERGE (di)-[:IMPLEMENTED_BY]->(output)
MERGE (output)-[:VERIFIED_BY]->(verification)
MERGE (verification)-[:HAS_RESULT]->(result);
```

## 3. Configure Vector Search and GraphRAG

### Create the vector index

The dimensions must match the embedding model. `text-embedding-3-small` uses 1,536 dimensions by default.

```cypher
CREATE VECTOR INDEX design_embeddings IF NOT EXISTS
FOR (item:DesignItem) ON item.embedding
OPTIONS {
  indexConfig: {
    `vector.dimensions`: 1536,
    `vector.similarity_function`: 'cosine'
  }
};
```

Creating the index does not populate `item.embedding`. Generate and store an embedding for every `DesignItem` before running vector retrieval.

### `graph_rag_pipeline.py`

This pipeline uses vector search to identify a relevant node and a Cypher traversal to retrieve its traceability evidence before asking the LLM to answer.

```python
import os

from neo4j import GraphDatabase
from neo4j_graphrag.embeddings import OpenAIEmbeddings
from neo4j_graphrag.generation import GraphRAG
from neo4j_graphrag.llm import OpenAILLM
from neo4j_graphrag.retrievers import VectorCypherRetriever


NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "password")

driver = GraphDatabase.driver(
    NEO4J_URI,
    auth=(NEO4J_USER, NEO4J_PASSWORD),
)

embedder = OpenAIEmbeddings(model="text-embedding-3-small")
llm = OpenAILLM(
    model_name="gpt-4o",
    model_params={"temperature": 0},
)

retrieval_query = """
MATCH (node)
OPTIONAL MATCH path =
  (node)-[:ADDRESSES|IMPLEMENTED_BY|VERIFIED_BY|HAS_RESULT*0..4]-(related:DesignItem)
WITH node, collect(DISTINCT {
  id: related.id,
  labels: labels(related),
  text: related.text
}) AS traceability
RETURN
  node.text AS text,
  {
    matchedItem: node.id,
    full_traceability: traceability
  } AS metadata,
  1.0 AS score
"""

retriever = VectorCypherRetriever(
    driver=driver,
    index_name="design_embeddings",
    embedder=embedder,
    retrieval_query=retrieval_query,
)

rag = GraphRAG(retriever=retriever, llm=llm)


def ask_graph_rag(question: str):
    response = rag.search(
        query_text=question,
        retriever_config={"top_k": 1},
        return_context=True,
    )
    return response.answer, response.retriever_result
```

Required environment variables:

```text
OPENAI_API_KEY=your-key
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your-password
```

## 4. Test Questions

| No. | Test question | Expected answer |
|---|---|---|
| Q1 | How is DI-001 implemented and verified? | DI-001 is implemented by DO-001, which is verified by VER-001. |
| Q2 | What risk does DI-001 address? | It addresses RISK-001, which states that excessive temperature may harm the user. |
| Q3 | Did the verification pass? | Yes. VER-001 passed, as recorded in RESULT-001; the alarm activated in 1.4 seconds. |

## 5. Evaluate the Answers with RAGAS

The following example evaluates faithfulness, response relevancy, context precision, and context recall. Package APIs can vary by RAGAS version, so pin and test the dependency version used by the project.

```python
from ragas import EvaluationDataset, evaluate
from ragas.metrics import (
    ContextPrecision,
    ContextRecall,
    Faithfulness,
    ResponseRelevancy,
)


evaluation_data = [
    {
        "user_input": "How is DI-001 implemented and verified?",
        "response": "DI-001 is implemented by DO-001, which is verified by VER-001.",
        "retrieved_contexts": [
            "Design Input DI-001 is implemented by Design Output DO-001. "
            "Design Output DO-001 is verified by Verification VER-001."
        ],
        "reference": "DI-001 is implemented by DO-001, which is verified by VER-001.",
    },
    {
        "user_input": "What risk does DI-001 address?",
        "response": (
            "DI-001 addresses RISK-001: excessive temperature may harm the user."
        ),
        "retrieved_contexts": [
            "Design Input DI-001 addresses Risk RISK-001. "
            "RISK-001 states that excessive temperature may harm the user."
        ],
        "reference": (
            "DI-001 addresses RISK-001, which states that excessive temperature "
            "may harm the user."
        ),
    },
    {
        "user_input": "Did the verification pass?",
        "response": (
            "Yes. VER-001 passed according to RESULT-001; the alarm activated "
            "in 1.4 seconds."
        ),
        "retrieved_contexts": [
            "Verification VER-001 has Test Result RESULT-001. The test passed, "
            "and the alarm activated in 1.4 seconds."
        ],
        "reference": (
            "Yes. VER-001 passed, as recorded in RESULT-001; the alarm activated "
            "in 1.4 seconds."
        ),
    },
]

dataset = EvaluationDataset.from_list(evaluation_data)
metrics = [
    Faithfulness(),
    ResponseRelevancy(),
    ContextPrecision(),
    ContextRecall(),
]

results = evaluate(dataset=dataset, metrics=metrics)
print(results)
```

| Metric | What it demonstrates |
|---|---|
| Faithfulness | The answer is supported by retrieved graph evidence rather than hallucinated. |
| Response relevancy | The answer directly addresses the engineer's question. |
| Context precision | Retrieval selects important traceability nodes without excessive noise. |
| Context recall | Retrieval does not omit required links in the traceability chain. |

## 6. Validate Graph Integrity with Cypher

### Traceability coverage

This query calculates the proportion of design inputs that have an implementation and verification path. The target is `1.0`, or 100%.

```cypher
MATCH (input:DesignInput)
OPTIONAL MATCH
  (input)-[:IMPLEMENTED_BY]->(:DesignOutput)-[:VERIFIED_BY]->(verification:Verification)
WITH input, count(verification) > 0 AS fullyTraced
RETURN avg(
  CASE WHEN fullyTraced THEN 1.0 ELSE 0.0 END
) AS traceabilityCoverage;
```

### Missing verification evidence

```cypher
MATCH (input:DesignInput)
WHERE NOT EXISTS {
  MATCH
    (input)-[:IMPLEMENTED_BY]->(:DesignOutput)-[:VERIFIED_BY]->(:Verification)
}
RETURN input.id AS unverifiedDesignInput;
```

## Five-Minute Presentation Flow

1. **Minute 1 — Visualize the data:** In Neo4j Browser, run `MATCH (n) RETURN n` to display the five nodes and four traceability relationships.
2. **Minute 2 — Ask a GraphRAG question:** Ask, “How is DI-001 implemented and verified, and what risk does it address?”
3. **Minute 3 — Show the combined result:** Display the LLM answer together with the retrieved traceability evidence.
4. **Minute 4 — Present the RAGAS results:** Show the automated evaluation scores for answer grounding and retrieval quality.
5. **Minute 5 — Demonstrate gap detection:** First show 100% traceability coverage. Then delete the verification relationship and rerun the integrity query.

Use this command only on disposable demo data:

```cypher
MATCH (:DesignOutput)-[relationship:VERIFIED_BY]->()
DELETE relationship;
```

The missing-evidence query should now report `DI-001`. This demonstrates that the system does more than generate text: it also understands and validates the engineering traceability structure.

