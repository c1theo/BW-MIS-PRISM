#!/usr/bin/env python3
"""Colab Account #1 CPU #1 driver for BW-MIS-PRISM on the 20 heaviest official MIS benchmarks."""

import subprocess
import sys
import zipfile
from pathlib import Path

WORK = Path("/content/mis_work")
WORK.mkdir(parents=True, exist_ok=True)
BUNDLE = Path("/content/mis_colab_bundle.zip")

cpp = WORK / "bw_mis_prism.cpp"
exe = WORK / "bw_mis_prism"
if not exe.exists():
    with zipfile.ZipFile(BUNDLE, "r") as zf:
        zf.extractall(WORK)
    print("[colab] Compiling bw_mis_prism.cpp with g++ -O3 -march=native -fopenmp -std=c++20 -Wall -Wextra -Werror", flush=True)
    comp = subprocess.run(
        ["g++", "-O3", "-march=native", "-fopenmp", "-std=c++20", "-Wall", "-Wextra", "-Werror", str(cpp), "-o", str(exe)],
        capture_output=True,
        text=True,
    )
    print(f"[colab] g++ rc={comp.returncode} stderr={comp.stderr.strip()!r}", flush=True)
    if comp.returncode != 0:
        sys.exit(comp.returncode)
    assert comp.stderr.strip() == "", f"Compiler warnings detected: {comp.stderr}"
else:
    print(f"[colab] Using compiled zero-warning binary {exe}", flush=True)

out_dir = WORK / "colab_results"
certs_dir = out_dir / "certs"
certs_dir.mkdir(parents=True, exist_ok=True)

colab_graphs = (
    "frb50-23-1,frb50-23-2,frb53-24-1,frb53-24-2,frb59-26-1,"
    "C1000-9,C2000-5,C2000-9,brock800-2,brock800-4,p-hat1500-3,keller6,MANN-a45,"
    "t60k,wing,fe_rotor,email-Enron,loc-gowalla,com-dblp,com-amazon"
)

# Suite A: Controlled Equal-Time 4-Arm Ablation (2.0s, 1T, 20 graphs x 4 arms = 80 runs)
subprocess.run(
    [
        sys.executable, str(WORK / "run_mis_suite.py"),
        "--exe", str(exe),
        "--data-dir", str(WORK / "data"),
        "--out-json", str(out_dir / "ablation_colab.json"),
        "--suite", "ablation",
        "--graphs", colab_graphs,
        "--time", "2.0",
        "--threads", "1",
        "--workers", "8",
        "--seed", "42",
        "--host-label", "colab-acct1-cpu1",
    ],
    check=True,
)

# Suite B: Deep Multi-Thread Push (8.0s, 4T, 20 graphs x 3 arms = 60 runs + 20 .mis.sol certs)
subprocess.run(
    [
        sys.executable, str(WORK / "run_mis_suite.py"),
        "--exe", str(exe),
        "--data-dir", str(WORK / "data"),
        "--out-json", str(out_dir / "deep_colab.json"),
        "--certs-dir", str(certs_dir),
        "--suite", "deep",
        "--graphs", colab_graphs,
        "--time", "8.0",
        "--threads", "4",
        "--workers", "2",
        "--seed", "42",
        "--host-label", "colab-acct1-cpu1",
    ],
    check=True,
)

out_zip = Path("/content/mis_colab_results.zip")
with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            zf.write(p, p.relative_to(out_dir))
print(f"[colab] ALL DONE! Packaged {out_zip} ({out_zip.stat().st_size} bytes)", flush=True)
