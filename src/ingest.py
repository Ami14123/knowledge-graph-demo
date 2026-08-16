"""
ingest.py
---------
Loads data/traceability_data.json into the graph store using the
design-control schema:

  (:Standard)
  (:Risk)
  (:UserNeed)      -[:DERIVES_TO]->        (:DesignInput)
  (:DesignInput)   -[:REALIZED_BY]->        (:DesignOutput)
  (:DesignOutput)  -[:VERIFIED_BY]->        (:Verification)
  (:UserNeed)      -[:VALIDATED_BY]->       (:Validation)
  (:DesignInput)   -[:MITIGATES]->          (:Risk)
  (:DesignInput)   -[:COMPLIES_WITH]->      (:Standard)

This mirrors an ISO 13485 / 21 CFR 820.30 design control traceability
matrix: User Needs -> Design Inputs -> Design Outputs -> Verification,
with Validation tying back to User Needs, and Risk Management (ISO 14971)
threaded through Design Inputs.
"""

import json
from pathlib import Path
from graph_store import GraphStore

DATA_PATH = Path(__file__).parent.parent / "data" / "traceability_data.json"


def load_data(path=DATA_PATH):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def build_graph(store: GraphStore, data: dict):
    for s in data["standards"]:
        store.merge_node("Standard", s["id"], name=s["name"], description=s["description"])

    for r in data["risks"]:
        store.merge_node("Risk", r["id"], hazard=r["hazard"], severity=r["severity"], cause=r["cause"])

    for un in data["user_needs"]:
        store.merge_node("UserNeed", un["id"], text=un["text"])

    for di in data["design_inputs"]:
        store.merge_node("DesignInput", di["id"], text=di["text"])
        if di.get("user_need"):
            store.merge_edge(di["user_need"], "DERIVES_TO", di["id"])
        if di.get("risk"):
            store.merge_edge(di["id"], "MITIGATES", di["risk"])
        if di.get("standard"):
            store.merge_edge(di["id"], "COMPLIES_WITH", di["standard"])

    for do in data["design_outputs"]:
        store.merge_node("DesignOutput", do["id"], text=do["text"])
        if do.get("design_input"):
            store.merge_edge(do["design_input"], "REALIZED_BY", do["id"])

    for ver in data["verifications"]:
        store.merge_node("Verification", ver["id"], text=ver["text"], result=ver["result"], date=ver["date"])
        if ver.get("design_output"):
            store.merge_edge(ver["design_output"], "VERIFIED_BY", ver["id"])

    for val in data["validations"]:
        store.merge_node("Validation", val["id"], text=val["text"], result=val["result"], date=val["date"])
        if val.get("user_need"):
            store.merge_edge(val["user_need"], "VALIDATED_BY", val["id"])

    return store


def main():
    store = GraphStore()
    data = load_data()
    build_graph(store, data)
    print(f"Graph built using backend: {store.backend}")
    counts = {}
    for label in ["Standard", "Risk", "UserNeed", "DesignInput", "DesignOutput", "Verification", "Validation"]:
        counts[label] = len(store.all_nodes(label))
    for k, v in counts.items():
        print(f"  {k:<14}: {v}")
    return store


if __name__ == "__main__":
    main()
