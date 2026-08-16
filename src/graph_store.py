"""
graph_store.py
---------------
Thin abstraction over a graph backend so the rest of the demo doesn't care
whether it's talking to a real Neo4j instance or an in-memory NetworkX graph.

- If NEO4J_URI / NEO4J_USER / NEO4J_PASSWORD env vars are set, uses Neo4j.
- Otherwise falls back to NetworkX (no server required) so the whole demo
  runs out of the box. Swap in real Neo4j later with zero code changes
  elsewhere in the project.
"""

import os
import networkx as nx


class GraphStore:
    def __init__(self):
        self.uri = os.environ.get("NEO4J_URI")
        self.user = os.environ.get("NEO4J_USER")
        self.password = os.environ.get("NEO4J_PASSWORD")

        if self.uri and self.user and self.password:
            from neo4j import GraphDatabase
            self.backend = "neo4j"
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        else:
            self.backend = "networkx"
            self._g = nx.MultiDiGraph()

    # ------------------------------------------------------------------ #
    # Write operations
    # ------------------------------------------------------------------ #
    def merge_node(self, label: str, node_id: str, **props):
        props = {k: v for k, v in props.items() if v is not None}
        if self.backend == "neo4j":
            with self._driver.session() as session:
                session.run(
                    f"MERGE (n:{label} {{id: $id}}) SET n += $props",
                    id=node_id, props=props,
                )
        else:
            self._g.add_node(node_id, label=label, **props)

    def merge_edge(self, src_id: str, rel: str, dst_id: str, **props):
        props = {k: v for k, v in props.items() if v is not None}
        if self.backend == "neo4j":
            with self._driver.session() as session:
                session.run(
                    f"""
                    MATCH (a {{id: $src}}), (b {{id: $dst}})
                    MERGE (a)-[r:{rel}]->(b)
                    SET r += $props
                    """,
                    src=src_id, dst=dst_id, props=props,
                )
        else:
            self._g.add_edge(src_id, dst_id, key=rel, rel=rel, **props)

    # ------------------------------------------------------------------ #
    # Read operations
    # ------------------------------------------------------------------ #
    def get_node(self, node_id: str):
        if self.backend == "neo4j":
            with self._driver.session() as session:
                rec = session.run("MATCH (n {id:$id}) RETURN n", id=node_id).single()
                return dict(rec["n"]) if rec else None
        else:
            if node_id not in self._g.nodes:
                return None
            return {"id": node_id, **self._g.nodes[node_id]}

    def neighbors(self, node_id: str, hops: int = 1, direction: str = "both"):
        """Return list of (node_dict, rel, direction) within N hops of node_id."""
        if self.backend == "neo4j":
            pattern = {
                "out": "(a {id:$id})-[r*1..%d]->(b)" % hops,
                "in": "(a {id:$id})<-[r*1..%d]-(b)" % hops,
                "both": "(a {id:$id})-[r*1..%d]-(b)" % hops,
            }[direction]
            with self._driver.session() as session:
                q = f"MATCH {pattern} RETURN DISTINCT b, [x IN r | type(x)] AS rels"
                results = session.run(q, id=node_id)
                out = []
                for rec in results:
                    out.append((dict(rec["b"]), rec["rels"], direction))
                return out
        else:
            if node_id not in self._g.nodes:
                return []
            visited = {}
            frontier = [node_id]
            seen = {node_id}
            depth = 0
            while frontier and depth < hops:
                nxt = []
                for n in frontier:
                    edges = []
                    if direction in ("out", "both"):
                        edges += [(n, v, d.get("rel"), "out") for _, v, d in self._g.out_edges(n, data=True)]
                    if direction in ("in", "both"):
                        edges += [(n, u, d.get("rel"), "in") for u, _, d in self._g.in_edges(n, data=True)]
                    for a, b, rel, dirn in edges:
                        if b not in seen:
                            seen.add(b)
                            visited[b] = (rel, dirn)
                            nxt.append(b)
                frontier = nxt
                depth += 1
            return [({"id": nid, **self._g.nodes[nid]}, [rel], dirn) for nid, (rel, dirn) in visited.items()]

    def all_nodes(self, label: str = None):
        if self.backend == "neo4j":
            q = "MATCH (n) RETURN n" if not label else f"MATCH (n:{label}) RETURN n"
            with self._driver.session() as session:
                return [dict(rec["n"]) for rec in session.run(q)]
        else:
            return [
                {"id": n, **d}
                for n, d in self._g.nodes(data=True)
                if label is None or d.get("label") == label
            ]

    def nodes_without_outgoing_rel(self, label: str, rel: str):
        """Find nodes of `label` that have no outgoing edge of type `rel` -
        the core query behind traceability-matrix gap analysis."""
        if self.backend == "neo4j":
            q = f"""
                MATCH (n:{label})
                WHERE NOT (n)-[:{rel}]->()
                RETURN n
            """
            with self._driver.session() as session:
                return [dict(rec["n"]) for rec in session.run(q)]
        else:
            out = []
            for n, d in self._g.nodes(data=True):
                if d.get("label") != label:
                    continue
                has_rel = any(
                    ed.get("rel") == rel for _, _, ed in self._g.out_edges(n, data=True)
                )
                if not has_rel:
                    out.append({"id": n, **d})
            return out

    def close(self):
        if self.backend == "neo4j":
            self._driver.close()
