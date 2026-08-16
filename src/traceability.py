"""
traceability.py
----------------
Builds a flat traceability matrix (User Need -> Design Input -> Design
Output -> Verification -> Validation) as a pandas DataFrame, and runs
classic design-control completeness / gap checks:

  - Design Inputs with no Design Output   (input not realized)
  - Design Outputs with no Verification   (unverified output)
  - User Needs with no Validation         (unvalidated need)
  - Design Inputs with no Risk linkage    (no documented risk control)

These are exactly the checks a design control / regulatory reviewer runs
by hand against a traceability matrix spreadsheet - here they're graph
queries instead.
"""

import pandas as pd
from graph_store import GraphStore


def build_matrix(store: GraphStore) -> pd.DataFrame:
    rows = []
    for un in store.all_nodes("UserNeed"):
        di_neighbors = [n for n, rels, d in store.neighbors(un["id"], hops=1, direction="out")
                         if n.get("label") == "DesignInput"]
        val_neighbors = [n for n, rels, d in store.neighbors(un["id"], hops=1, direction="out")
                          if n.get("label") == "Validation"]
        val_text = "; ".join(f"{v['id']} ({v.get('result')})" for v in val_neighbors) or "— MISSING —"

        if not di_neighbors:
            rows.append({
                "UserNeed": un["id"], "DesignInput": "— MISSING —", "DesignOutput": "",
                "Verification": "", "Validation": val_text, "Risk": "",
            })
            continue

        for di in di_neighbors:
            do_neighbors = [n for n, rels, d in store.neighbors(di["id"], hops=1, direction="out")
                             if n.get("label") == "DesignOutput"]
            risk_neighbors = [n for n, rels, d in store.neighbors(di["id"], hops=1, direction="out")
                               if n.get("label") == "Risk"]
            risk_text = "; ".join(r["id"] for r in risk_neighbors) or "—"

            if not do_neighbors:
                rows.append({
                    "UserNeed": un["id"], "DesignInput": di["id"], "DesignOutput": "— MISSING —",
                    "Verification": "", "Validation": val_text, "Risk": risk_text,
                })
                continue

            for do in do_neighbors:
                ver_neighbors = [n for n, rels, d in store.neighbors(do["id"], hops=1, direction="out")
                                  if n.get("label") == "Verification"]
                ver_text = "; ".join(f"{v['id']} ({v.get('result')})" for v in ver_neighbors) or "— MISSING —"
                rows.append({
                    "UserNeed": un["id"], "DesignInput": di["id"], "DesignOutput": do["id"],
                    "Verification": ver_text, "Validation": val_text, "Risk": risk_text,
                })

    return pd.DataFrame(rows)


def gap_analysis(store: GraphStore) -> dict:
    return {
        "design_inputs_without_output": [
            n["id"] for n in store.nodes_without_outgoing_rel("DesignInput", "REALIZED_BY")
        ],
        "design_outputs_without_verification": [
            n["id"] for n in store.nodes_without_outgoing_rel("DesignOutput", "VERIFIED_BY")
        ],
        "user_needs_without_validation": [
            n["id"] for n in store.nodes_without_outgoing_rel("UserNeed", "VALIDATED_BY")
        ],
        "design_inputs_without_risk_link": [
            n["id"] for n in store.nodes_without_outgoing_rel("DesignInput", "MITIGATES")
        ],
    }


if __name__ == "__main__":
    from ingest import main as ingest_main
    store = ingest_main()
    df = build_matrix(store)
    pd.set_option("display.max_colwidth", 40)
    print("\n=== Traceability Matrix ===")
    print(df.to_string(index=False))

    print("\n=== Gap Analysis ===")
    for k, v in gap_analysis(store).items():
        print(f"  {k}: {v if v else 'None — fully traced'}")
