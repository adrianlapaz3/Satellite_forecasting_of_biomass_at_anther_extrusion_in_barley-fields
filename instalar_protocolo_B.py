#!/usr/bin/env python3
"""Preview and explicitly activate the 2026 holdout while preserving old outputs."""
import argparse
import ast
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

M2 = "2_Satellite_data_preparation"
M3 = "3_NDVI_Seq2Seq_modelling"
STAGES = ["3_1_Horizon_construction", "3_2_Hyperparameter_optimization",
          "3_3_Model_training", "3_4_Experiment_evaluation",
          "3_5_Benchmark_models", "3_6_Model_comparison"]
HERE = Path(__file__).resolve().parent

def fingerprint(path):
    if path.suffix == ".ipynb":
        nb = json.loads(path.read_text())
        contents = json.dumps([(c["cell_type"], "".join(c["source"])) for c in nb["cells"]], ensure_ascii=False)
        return hashlib.sha256(contents.encode()).hexdigest()
    return hashlib.sha256(path.read_bytes()).hexdigest()

def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".protocol-B-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)

def revised_extra(path):
    """Retain the installed benchmark's actual code, e.g. figure saving and thread settings."""
    nb = json.loads(path.read_text(encoding="utf-8"))
    guard = '''# Revised temporal protocol: reject the previous split before reading results.
import importlib
import sys
if str(projectDirectory) not in sys.path:
    sys.path.insert(0, str(projectDirectory))
_temporal_guard = importlib.import_module("3_NDVI_Seq2Seq_modelling.src.prepareData")
_temporal_guard.verifyTemporalCompact(compactDirectory, ROLES)
'''
    roles = '("train", "validation", "test")' if path.name.startswith("3_6") else '("train", "validation")'
    guard = guard.replace("ROLES", roles)
    injected = False
    for c in nb["cells"]:
        s = "".join(c["source"])
        if c["cell_type"] == "markdown":
            s = s.replace("The development population comprises the 2019, 2020, 2021, 2022, 2023, and 2026 growing seasons.",
                          "Training uses the complete 2019–2023 seasons; validation uses the 2026 season exclusively.")
            # Existing descriptions of the retrospective evaluation remain correct.
        elif c["cell_type"] == "code":
            c["outputs"] = []; c["execution_count"] = None
            c["metadata"].pop("execution", None)
            if not injected and "compactDirectory =" in s and "projectDirectory" in s:
                s += "\n\n" + guard
                injected = True
            ast.parse(s)
        c["source"] = s.splitlines(keepends=True)
    if not injected:
        raise ValueError(f"Could not safely locate the compact dataset configuration in {path}")
    import uuid
    nb["cells"].insert(1, {"cell_type":"markdown","id":uuid.uuid4().hex[:8],"metadata":{},
        "source":["**Revised temporal protocol.** Training: 2019–2023. Validation/selection: 2026. Re-evaluated Test: 2024–2025. All outputs are to be generated again under this protocol."]})
    for k in ("widgets", "vast_execution", "execution"): nb["metadata"].pop(k,None)
    return (json.dumps(nb, ensure_ascii=False, indent=1)+"\n").encode()

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=Path.cwd())
    parser.add_argument("--apply",action="store_true",help="Archive old directories and install the new protocol.")
    args = parser.parse_args()
    root = args.root.resolve()
    if not (root/M2/"src").is_dir() or not (root/M3/"src").is_dir():
        raise SystemExit("Run from ~/article or pass --root.")
    archiveRoot = root/".protocol_backups"
    marker = archiveRoot/"protocol_B_activated.json"
    if marker.exists():
        raise SystemExit(f"Already activated; refusing to archive the new outputs: {marker}")
    expected = json.loads((HERE/"expected_sources.json").read_text())
    files = {}
    for path in sorted((HERE/"payload").rglob("*")):
        if not path.is_file(): continue
        relative = path.relative_to(HERE/"payload")
        destination = root/relative
        if destination.is_symlink() or not destination.is_file():
            raise SystemExit(f"Expected current source missing or symlinked: {destination}")
        if fingerprint(destination) not in (expected[relative.as_posix()],fingerprint(path)):
            raise SystemExit(f"Source changed since review; no changes made: {relative}")
        files[relative] = path.read_bytes()
    for name in ("3_5_1_Reference_models.ipynb","3_5_2_Parametric_curve.ipynb","3_5_3_LightGBM.ipynb","3_6_Model_comparison.ipynb"):
        rel = Path(M3)/("3_6_Model_comparison" if name.startswith("3_6") else "3_5_Benchmark_models")/name
        p = root/rel
        if not p.is_file() or p.is_symlink():
            raise SystemExit(f"Missing canonical notebook: {rel}. Correct the location first; no changes made.")
        files[rel] = revised_extra(p)
    generated = [Path(M2)/part for part in ("data","figures")]
    generated += [Path(M3)/stage/part for stage in STAGES for part in ("data","figures")]
    generated += [Path(M3)/part for part in (".gpuLauncher",)]
    generated = [p for p in generated if (root/p).exists()]
    # Check for symlinks/other filesystems before moving any old generated directories.
    for rel in generated:
        p=root/rel
        if not p.is_dir() or p.is_symlink() or p.stat().st_dev != root.stat().st_dev:
            raise SystemExit(f"Unsafe to archive directory by rename: {rel}")
    # Separate old transfer sessions so importing a previous run cannot contaminate B.
    for rel in [Path(".vast_control"),Path(".vast_downloads")]:
        if (root/rel).exists():
            if not (root/rel).is_dir() or (root/rel).is_symlink() or (root/rel).stat().st_dev!=root.stat().st_dev:
                raise SystemExit(f"Unsafe directory: {rel}")
            generated.append(rel)
    archive = archiveRoot / ("before_B_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    print(f"{len(files)} source files to replace (backup first).")
    print("Directories to archive by rename, not delete:")
    for rel in generated: print(" ",rel)
    print("Archive:",archive)
    print("Module 1 acquisition data, other modules and SSH configuration will not be modified.")
    if not args.apply:
        print("Preview only. Stop active runs/followers and check free space; use --apply when ready.")
        return
    archive.mkdir(parents=True)
    # Backup each file before modifying any sources, including benchmark notebook outputs.
    for rel in files:
        backup = archive/"sources"/rel
        backup.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(root/rel,backup)
    moved=[]; installed=[]
    try:
        for rel in generated:
            target=archive/"generated"/rel
            target.parent.mkdir(parents=True,exist_ok=True)
            (root/rel).rename(target);moved.append(rel)
        for rel,contents in files.items():
            atomic(root/rel,contents);installed.append(rel)
        # Keep generated archives and notebook journals out of Git using local exclusions.
        exclude=root/".git"/"info"/"exclude"
        if exclude.parent.is_dir():
            old=exclude.read_text() if exclude.exists() else ""
            lines=["/.protocol_backups/","/.protocol_B/","/.notebook_runs/"]
            extra=[line for line in lines if line not in old.splitlines()]
            if extra: atomic(exclude,(old.rstrip()+"\n"+"\n".join(extra)+"\n").encode())
        atomic(marker,json.dumps({"policy":"temporalHoldout2026","archive":str(archive),
                "archived":[str(x) for x in moved],"installed":[str(x) for x in installed]},indent=2).encode())
    except BaseException:
        for rel in reversed(installed): atomic(root/rel,(archive/"sources"/rel).read_bytes())
        for rel in reversed(moved): (archive/"generated"/rel).rename(root/rel)
        raise
    print("Activated. Previous sources and outputs preserved:", archive)
    print("Do not use the previous Vast session. Regenerate 2.1–3.1.2 locally before sending new compact inputs.")

if __name__=="__main__": main()
