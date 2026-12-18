#!/usr/bin/env python3
"""Run preprocessing in order with actual cell outputs and figures; stop at first failure."""
import argparse
from datetime import datetime, timezone
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

M2="2_Satellite_data_preparation"
M3="3_NDVI_Seq2Seq_modelling"
steps = [
    ("2.1",M2+"/2_1_Data_splitting.ipynb"),
    ("2.2",M2+"/2_2_Data_cleaning.ipynb"),
    ("2.3",M2+"/2_3_NDVI_gap_filling.ipynb"),
    ("2.4",M2+"/2_4_Auxiliary_input_preparation.ipynb"),
    ("2.5",M2+"/2_5_Forecasting_dataset_construction.ipynb"),
    ("3.1.1",M3+"/3_1_Horizon_construction/3_1_Horizon_construction.ipynb"),
    ("3.1.2",M3+"/3_1_Horizon_construction/3_1_2_Modeling_dataset_construction.ipynb"),
]
def source(path):
    return [(c["cell_type"],"".join(c["source"])) for c in json.loads(path.read_text())["cells"]]

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root",type=Path,default=Path.cwd())
    ap.add_argument("--from",dest="start",choices=[x for x,_ in steps],default="2.1")
    ap.add_argument("--through",dest="end",choices=[x for x,_ in steps],default="3.1.2")
    args=ap.parse_args()
    root=args.root.resolve()
    if not (root/".protocol_backups/protocol_B_activated.json").is_file():
        raise SystemExit("Activate the revised protocol first.")
    sys.path.insert(0,str(root))
    executor=root/M3/"src"/"executeNotebook.py"
    labels=[x for x,_ in steps]
    if labels.index(args.start)>labels.index(args.end): raise SystemExit("Invalid stage order.")
    archive=root/".notebook_runs"/("B_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f"))
    archive.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,ARTICLE_ROOT=str(root),CUDA_VISIBLE_DEVICES="",PYTHONUNBUFFERED="1")
    for stage,relative in steps[labels.index(args.start):labels.index(args.end)+1]:
        p=root/relative
        print("START",stage,p,flush=True)
        subprocess.run([sys.executable,str(executor),str(p),"--root",str(root),"--archive",str(archive)],
                       check=True,env=env,cwd=root)
        saved=archive/relative
        nb=json.loads(saved.read_text())
        if nb.get("metadata",{}).get("vast_execution",{}).get("status")!="COMPLETE" or source(p)!=source(saved):
            raise RuntimeError(f"Notebook journal not complete or source changed: {saved}")
        fd,tmp=tempfile.mkstemp(prefix=".executed-",dir=p.parent)
        try:
            with os.fdopen(fd,"wb") as f: f.write(saved.read_bytes()); f.flush(); os.fsync(f.fileno())
            os.replace(tmp,p)
        finally: Path(tmp).unlink(missing_ok=True)
        # Persist the actual images that the notebook displayed in addition to scientific exports.
        import shutil
        folder=saved.parent/"figures"/p.stem
        if folder.is_dir(): shutil.copytree(folder,p.parent/"figures"/"executed_notebooks"/p.stem,dirs_exist_ok=True)
        print("COMPLETE",stage,"journal:",saved,flush=True)
        if stage=="2.3":
            manifest=root/M2/"data/reconstructedNdvi/retrospective/gapFillingConfiguration.json"
            method=json.loads(manifest.read_text())["selectedMethod"]
            if method!="M3": raise RuntimeError(f"Revised LOYO selected {method} rather than M3. Review notebook 2.3 before proceeding.")
    print("Finished. Archive:",archive,flush=True)

if __name__=="__main__":main()
