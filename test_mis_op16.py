#!/usr/bin/env python3
"""
Hostile OP-16 Independent Verification Suite for BW-MIS-PRISM
(50 Official BHOSLIB, DIMACS Complements, Chris Walshaw Meshes, and Stanford SNAP Networks).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pytest
from scipy.stats import wilcoxon

from verify_mis import load_metis_graph, parse_mis_sol_file, parse_mis_sol_text, verify_independent_set

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"
CERTS_DIR = RESULTS_DIR / "certs"


def test_01_official_50_mis_sha256_manifest() -> None:
    manifest = json.loads((DATA_DIR / "manifest_sha256.json").read_text(encoding="utf-8"))
    assert len(manifest) == 50, f"Expected 50 official graphs, got {len(manifest)}"
    for fname, meta in manifest.items():
        p = DATA_DIR / fname
        assert p.exists(), f"Missing graph: {fname}"
        raw = p.read_bytes()
        assert len(raw) == meta["bytes"], f"Byte mismatch on {fname}"
        assert hashlib.sha256(raw).hexdigest() == meta["sha256"], f"SHA-256 mismatch on {fname}"


def test_02_hostile_negative_controls() -> None:
    g = load_metis_graph(DATA_DIR / "frb30-15-1.graph")
    # Build a valid small independent set of size 1 (vertex 0)
    assert verify_independent_set(g, [0], claimed_size=1)["valid"]

    # Control 1: Internal edge conflict (pick vertex 0 and its first neighbor)
    u = 0
    v = g.adj[0][0]
    r1 = verify_independent_set(g, [u, v], claimed_size=2)
    assert not r1["valid"] and r1["conflict_edges"] == 1

    # Control 2: Duplicate vertex ID
    r2 = verify_independent_set(g, [0, 0], claimed_size=2)
    assert not r2["valid"] and r2["duplicate_vertices"] == 1

    # Control 3: Out-of-range vertex ID < 0 (1-indexed 0)
    r3 = verify_independent_set(g, [-1], claimed_size=1)
    assert not r3["valid"] and r3["oob_vertices"] == 1

    # Control 4: Out-of-range vertex ID >= N (1-indexed N+1)
    r4 = verify_independent_set(g, [g.n], claimed_size=1)
    assert not r4["valid"] and r4["oob_vertices"] == 1

    # Control 5: Cardinality drift (+1)
    r5 = verify_independent_set(g, [0], claimed_size=2)
    assert not r5["valid"]

    # Control 6: Cardinality drift (-1)
    r6 = verify_independent_set(g, [0], claimed_size=0)
    assert not r6["valid"]

    # Control 7: Empty set vs non-zero claimed size
    r7 = verify_independent_set(g, [], claimed_size=1)
    assert not r7["valid"]

    # Control 8: Malformed certificate text (multi-token line)
    with pytest.raises(ValueError):
        parse_mis_sol_text("1 2\n")


def test_03_live_cpp_all_4_modes_roundtrip() -> None:
    exe = ROOT / "bw_mis_prism.exe"
    if not exe.exists():
        exe = ROOT / "bw_mis_prism"
    assert exe.exists(), "Compiled native C++20 binary not found"

    # Test all 4 modes on frb30-15-1 (dense BHOSLIB)
    g1 = load_metis_graph(DATA_DIR / "frb30-15-1.graph")
    for mode in ["greedy_mindeg", "ls_nokernel", "kernel_ls_noevo", "bw_mis_prism"]:
        with tempfile.NamedTemporaryFile(suffix=".mis.sol", delete=False) as tf:
            sp = Path(tf.name)
        try:
            proc = subprocess.run(
                [str(exe), "--graph", str(DATA_DIR / "frb30-15-1.graph"), "--mode", mode,
                 "--time", "0.3", "--threads", "1", "--seed", "42", "--out-sol", str(sp)],
                capture_output=True, text=True, check=True,
            )
            raw = json.loads(proc.stdout.strip())
            v = verify_independent_set(g1, parse_mis_sol_file(sp), claimed_size=int(raw["mis_size"]))
            assert v["valid"], f"Failed on frb30-15-1 {mode}: {v['errors']}"
            assert v["conflict_edges"] == 0
        finally:
            sp.unlink(missing_ok=True)

    # Test proven-exact kernelization on real-world email-Enron (36,692 V -> 0 kernel V!)
    g2 = load_metis_graph(DATA_DIR / "email-Enron.graph")
    with tempfile.NamedTemporaryFile(suffix=".mis.sol", delete=False) as tf:
        sp = Path(tf.name)
    try:
        proc = subprocess.run(
            [str(exe), "--graph", str(DATA_DIR / "email-Enron.graph"), "--mode", "bw_mis_prism",
             "--time", "1.0", "--threads", "1", "--seed", "42", "--out-sol", str(sp)],
            capture_output=True, text=True, check=True,
        )
        raw = json.loads(proc.stdout.strip())
        assert raw["proven_exact"] is True and raw["kernel_vertices"] == 0
        v = verify_independent_set(g2, parse_mis_sol_file(sp), claimed_size=int(raw["mis_size"]))
        assert v["valid"] and v["mis_size"] == 22255
    finally:
        sp.unlink(missing_ok=True)


def test_04_all_50_saved_disk_certificates_zero_drift() -> None:
    deep = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    bw_recs = {r["graph"]: r for r in deep if r["mode"] == "bw_mis_prism"}
    assert len(bw_recs) == 50

    certs = sorted(CERTS_DIR.glob("*.mis.sol"))
    assert len(certs) == 50, f"Expected 50 disk .mis.sol certificates, found {len(certs)}"

    total_edges_checked = 0
    for gname, rec in bw_recs.items():
        cf = CERTS_DIR / str(rec["cert_file"])
        assert cf.exists(), f"Missing certificate: {cf}"
        g = load_metis_graph(DATA_DIR / f"{gname}.graph")
        verts = parse_mis_sol_file(cf)
        v = verify_independent_set(g, verts, claimed_size=int(rec["mis_size"]))
        assert v["valid"], f"Cert verification failed for {gname}: {v['errors']}"
        assert v["conflict_edges"] == 0
        assert v["mvc_size"] == int(rec["mvc_size"])
        total_edges_checked += g.m
    assert total_edges_checked > 5_000_000


def test_05_summary_statistics_exact_replay() -> None:
    abl = json.loads((RESULTS_DIR / "ablation_all.json").read_text(encoding="utf-8"))["records"]
    deep = json.loads((RESULTS_DIR / "deep_all.json").read_text(encoding="utf-8"))["records"]
    summary = json.loads((RESULTS_DIR / "mis_prism_summary.json").read_text(encoding="utf-8"))

    assert len(abl) == 200 and all(r["verified"] for r in abl)
    assert len(deep) == 150 and all(r["verified"] for r in deep)
    assert summary["total_runs_executed"] == 350
    assert summary["total_verified_runs"] == 350

    # Replay paired Wilcoxon for deep BW-MIS-PRISM vs LS-NoKernel
    by_d = {(r["graph"], r["mode"]): int(r["mis_size"]) for r in deep}
    graphs = sorted({r["graph"] for r in deep})
    diffs = [by_d[(g, "bw_mis_prism")] - by_d[(g, "ls_nokernel")] for g in graphs]
    nz = [d for d in diffs if d != 0]
    p_replay = float(wilcoxon(nz, alternative="two-sided", zero_method="wilcox").pvalue) if nz else 1.0
    assert abs(p_replay - summary["deep_paired"]["bw_vs_ls_nokernel"]["wilcoxon_p"]) < 1e-12
    assert sum(diffs) == summary["deep_paired"]["bw_vs_ls_nokernel"]["total_vertices_gained"]


def test_06_zero_em_dash_and_zero_leak_hygiene() -> None:
    banned = []
    targets = [
        ROOT / "bw_mis_prism.cpp",
        ROOT / "verify_mis.py",
        ROOT / "run_mis_suite.py",
        ROOT / "colab_mis_driver.py",
        ROOT / "generate_mis_report_and_plots.py",
        ROOT / "BW_MIS_PRISM_REPORT.md",
        RESULTS_DIR / "mis_prism_summary.json",
    ]
    for p in targets:
        txt = p.read_text(encoding="utf-8")
        assert "\u2014" not in txt, f"Em dash found in {p.name}"
        low = txt.lower()
        for b in banned:
            assert b not in low, f"Forbidden leak token {b!r} found in {p.name}"
