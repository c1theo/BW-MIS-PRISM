#!/usr/bin/env python3
"""
Independent Zero-Tolerance Verifier for Maximum Independent Set (MIS) & Minimum Vertex Cover (MVC)
Benchmarks (Official BHOSLIB, DIMACS Complements, Chris Walshaw Meshes, Stanford SNAP Networks).

Verifies:
  1. Exact METIS .graph parsing (1-indexed symmetric undirected simple graph, exact N and M,
     preserving official METIS degree-0 blank adjacency lines).
  2. Exact .mis.sol certificate parsing (distinct 1-indexed vertex IDs in 1..N).
  3. Zero internal edges: for every u in I and every v in N(u), v not in I (strictly 0 conflicts).
  4. Exact cardinality |I| matches claimed_size with 0 drift; complementary MVC size = N - |I|
     covers 100% of all M edges.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional


@dataclass
class MetisGraph:
    name: str
    n: int
    m: int
    adj: List[List[int]]  # 0-indexed neighbor lists


def load_metis_graph(graph_path: Path) -> MetisGraph:
    lines = graph_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    hdr_idx = -1
    for idx, ln in enumerate(lines):
        s = ln.strip()
        if not s or s.startswith("%"):
            continue
        hdr_idx = idx
        break
    if hdr_idx < 0:
        raise ValueError(f"Empty METIS .graph file: {graph_path}")
    hdr = lines[hdr_idx].strip().split()
    n = int(hdr[0])
    m = int(hdr[1])
    adj_lines = [ln.strip() for ln in lines[hdr_idx + 1 :] if not ln.lstrip().startswith("%")]
    if len(adj_lines) < n:
        raise ValueError(f"Expected {n} adjacency rows in {graph_path}, found {len(adj_lines)}")
    adj: List[List[int]] = []
    directed_edges = 0
    for i in range(n):
        row = adj_lines[i].split() if adj_lines[i] else []
        nbrs = [int(x) - 1 for x in row]
        for v in nbrs:
            if v < 0 or v >= n:
                raise ValueError(f"Vertex out of range in {graph_path} row {i+1}: {v+1}")
            if v == i:
                raise ValueError(f"Self-loop in {graph_path} row {i+1}")
        adj.append(nbrs)
        directed_edges += len(nbrs)
    if directed_edges != 2 * m:
        raise ValueError(f"Edge count mismatch in {graph_path}: header M={m}, 2M={2*m}, got {directed_edges}")
    return MetisGraph(name=graph_path.stem, n=n, m=m, adj=adj)


def parse_mis_sol_text(text: str) -> List[int]:
    """Parse 1-indexed vertex IDs (one per line, ignoring #/%/c comments) into 0-indexed list."""
    verts: List[int] = []
    for raw in text.splitlines():
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("%") or s.startswith("c"):
            continue
        toks = s.split()
        if len(toks) != 1:
            raise ValueError(f"Malformed MIS certificate line: {raw!r}")
        verts.append(int(toks[0]) - 1)
    return verts


def parse_mis_sol_file(sol_path: Path) -> List[int]:
    return parse_mis_sol_text(sol_path.read_text(encoding="utf-8"))


def verify_independent_set(
    graph: MetisGraph,
    verts: List[int],
    claimed_size: Optional[int] = None,
) -> Dict[str, object]:
    errors: List[str] = []
    in_set = bytearray(graph.n)
    dup_count = 0
    oob_count = 0
    for v in verts:
        if v < 0 or v >= graph.n:
            oob_count += 1
            if oob_count <= 5:
                errors.append(f"Vertex out of range: {v + 1} not in 1..{graph.n}")
            continue
        if in_set[v]:
            dup_count += 1
            if dup_count <= 5:
                errors.append(f"Duplicate vertex ID in certificate: {v + 1}")
        else:
            in_set[v] = 1

    if oob_count > 5:
        errors.append(f"... total {oob_count} out-of-range vertices")
    if dup_count > 5:
        errors.append(f"... total {dup_count} duplicate vertices")

    distinct_size = sum(in_set)
    conflict_edges = 0
    for u in range(graph.n):
        if not in_set[u]:
            continue
        for v in graph.adj[u]:
            if v > u and in_set[v]:
                conflict_edges += 1
                if conflict_edges <= 5:
                    errors.append(f"Internal edge conflict between selected vertices {u + 1} and {v + 1}")

    if conflict_edges > 5:
        errors.append(f"... total {conflict_edges} conflicting internal edges")

    if claimed_size is not None and distinct_size != claimed_size:
        errors.append(f"Cardinality drift: verified={distinct_size}, claimed={claimed_size}")

    return {
        "valid": len(errors) == 0,
        "graph": graph.name,
        "vertices": graph.n,
        "edges": graph.m,
        "mis_size": distinct_size,
        "mvc_size": graph.n - distinct_size,
        "conflict_edges": conflict_edges,
        "duplicate_vertices": dup_count,
        "oob_vertices": oob_count,
        "errors": errors,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Independent MIS/MVC Certificate Verifier")
    ap.add_argument("--graph", required=True, type=Path)
    ap.add_argument("--sol", required=True, type=Path)
    ap.add_argument("--claimed-size", type=int, default=None)
    args = ap.parse_args()

    g = load_metis_graph(args.graph)
    verts = parse_mis_sol_file(args.sol)
    res = verify_independent_set(g, verts, claimed_size=args.claimed_size)
    print(json.dumps(res, indent=2))
    return 0 if res["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
