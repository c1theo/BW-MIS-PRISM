#!/usr/bin/env python3
"""
Parallel Controlled Benchmark & Independent Verification Runner for BW-MIS-PRISM
(Official BHOSLIB, DIMACS Complements, Chris Walshaw Meshes, Stanford SNAP Networks).
Every single run is independently verified by verify_mis.py (0 internal edges, 0 duplicates,
0 cardinality drift). Solver receives ONLY raw .graph (strictly blind to BKS).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

from verify_mis import load_metis_graph, parse_mis_sol_file, verify_independent_set

ABLATION_MODES = ["greedy_mindeg", "ls_nokernel", "kernel_ls_noevo", "bw_mis_prism"]
DEEP_MODES = ["ls_nokernel", "kernel_ls_noevo", "bw_mis_prism"]


def run_one_job(job: Dict[str, object]) -> Dict[str, object]:
    exe = str(job["exe"])
    graph_path = Path(str(job["graph_path"]))
    graph_name = str(job["graph"])
    family = str(job["family"])
    mode = str(job["mode"])
    time_limit = float(job["time_limit"])
    threads = int(job["threads"])
    seed = int(job["seed"])
    bks = job.get("bks")
    bks_proven_opt = bool(job.get("bks_proven_opt", False))
    keep_sol = job.get("keep_sol")

    if keep_sol:
        out_p = Path(str(keep_sol))
        out_p.parent.mkdir(parents=True, exist_ok=True)
        cleanup = False
    else:
        fd, tmp_name = tempfile.mkstemp(prefix=f"mis_{graph_name}_{mode}_", suffix=".mis.sol")
        os.close(fd)
        out_p = Path(tmp_name)
        cleanup = True

    try:
        cmd = [
            exe,
            "--graph", str(graph_path),
            "--mode", mode,
            "--time", f"{time_limit:.3f}",
            "--threads", str(threads),
            "--seed", str(seed),
            "--out-sol", str(out_p),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=max(90, int(time_limit * 6 + 60)))
        if proc.returncode != 0:
            raise RuntimeError(f"Solver failed rc={proc.returncode} on {graph_name} {mode}: {proc.stderr.strip()}")
        raw = json.loads(proc.stdout.strip())
        g = load_metis_graph(graph_path)
        verts = parse_mis_sol_file(out_p)
        v = verify_independent_set(g, verts, claimed_size=int(raw["mis_size"]))
        if not v["valid"]:
            raise RuntimeError(f"INDEPENDENT VERIFICATION FAILED on {graph_name} {mode}: {v['errors']}")

        mis_sz = int(raw["mis_size"])
        bks_int = int(bks) if bks is not None else None
        pct_of_bks = round(100.0 * mis_sz / bks_int, 4) if (bks_int and bks_int > 0) else None

        return {
            "graph": graph_name,
            "family": family,
            "vertices": g.n,
            "edges": g.m,
            "mode": mode,
            "time_limit": time_limit,
            "threads": threads,
            "seed": seed,
            "mis_size": mis_sz,
            "mvc_size": int(v["mvc_size"]),
            "bks": bks_int,
            "bks_proven_opt": bks_proven_opt,
            "pct_of_bks": pct_of_bks,
            "conflict_edges": int(v["conflict_edges"]),
            "verified": True,
            "kernel_vertices": int(raw["kernel_vertices"]),
            "kernel_edges": int(raw["kernel_edges"]),
            "kernel_reduction_pct": float(raw["kernel_reduction_pct"]),
            "proven_exact": bool(raw["proven_exact"]),
            "kernel_s": float(raw["kernel_s"]),
            "deg01_reduced": int(raw["deg01_reduced"]),
            "fold2_reduced": int(raw["fold2_reduced"]),
            "dom_reduced": int(raw["dom_reduced"]),
            "twin_reduced": int(raw["twin_reduced"]),
            "unconf_reduced": int(raw["unconf_reduced"]),
            "nt_reduced": int(raw["nt_reduced"]),
            "swaps_12": int(raw["swaps_12"]),
            "swaps_23": int(raw["swaps_23"]),
            "perturbs": int(raw["perturbs"]),
            "recomb_calls": int(raw["recomb_calls"]),
            "recomb_wins": int(raw["recomb_wins"]),
            "restarts": int(raw["restarts"]),
            "total_s": float(raw["total_s"]),
            "cert_file": str(out_p.name) if keep_sol else None,
        }
    finally:
        if cleanup and out_p.exists():
            out_p.unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Parallel Official MIS/MVC Benchmark Runner")
    ap.add_argument("--exe", required=True, type=Path)
    ap.add_argument("--data-dir", required=True, type=Path)
    ap.add_argument("--out-json", required=True, type=Path)
    ap.add_argument("--certs-dir", type=Path, default=None)
    ap.add_argument("--suite", choices=["ablation", "deep"], required=True)
    ap.add_argument("--graphs", required=True)
    ap.add_argument("--time", type=float, default=2.0)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--host-label", type=str, default="local")
    args = ap.parse_args()

    exe = args.exe.resolve()
    graphs = [g.strip() for g in args.graphs.split(",") if g.strip()]
    reg = json.loads((args.data_dir / "mis_bks_registry.json").read_text(encoding="utf-8"))
    modes = ABLATION_MODES if args.suite == "ablation" else DEEP_MODES

    jobs: List[Dict[str, object]] = []
    for gname in graphs:
        info = reg[gname]
        gp = args.data_dir / f"{gname}.graph"
        for mode in modes:
            keep = None
            if args.certs_dir and args.suite == "deep" and mode == "bw_mis_prism":
                keep = str(args.certs_dir / f"{gname}_bw_mis_prism.mis.sol")
            jobs.append({
                "exe": str(exe),
                "graph_path": str(gp),
                "graph": gname,
                "family": info["family"],
                "mode": mode,
                "time_limit": args.time,
                "threads": args.threads,
                "seed": args.seed,
                "bks": info.get("bks"),
                "bks_proven_opt": info.get("bks_proven_opt", False),
                "keep_sol": keep,
            })

    t_start = time.perf_counter()
    print(
        f"[{args.host_label}] Starting suite={args.suite} jobs={len(jobs)} workers={args.workers} "
        f"time={args.time}s threads={args.threads} graphs={len(graphs)}",
        flush=True,
    )

    results: List[Dict[str, object]] = []
    done = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_one_job, j) for j in jobs]
        for f in concurrent.futures.as_completed(futs):
            rec = f.result()
            results.append(rec)
            done += 1
            if done % 10 == 0 or done == len(jobs):
                el = time.perf_counter() - t_start
                print(
                    f"[{args.host_label}] {done}/{len(jobs)} ({el:.1f}s) last={rec['graph']} "
                    f"{rec['mode']} mis={rec['mis_size']} (BKS={rec['bks']}, kRed={rec['kernel_reduction_pct']:.1f}%)",
                    flush=True,
                )

    order_g = {g: i for i, g in enumerate(graphs)}
    order_m = {m: i for i, m in enumerate(modes)}
    results.sort(key=lambda r: (order_g[str(r["graph"])], order_m[str(r["mode"])]))

    payload = {
        "suite": args.suite,
        "host": args.host_label,
        "time_limit": args.time,
        "threads": args.threads,
        "seed": args.seed,
        "total_runs": len(results),
        "all_verified": all(bool(r["verified"]) for r in results),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "records": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"[{args.host_label}] DONE suite={args.suite}: {len(results)}/{len(jobs)} verified in {payload['elapsed_s']}s -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
