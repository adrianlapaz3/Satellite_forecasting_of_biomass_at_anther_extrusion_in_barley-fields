"""Install only infrastructure changes, preserving existing repository files."""
from pathlib import Path
from datetime import datetime
import argparse
import hashlib
import json
import shutil
import os
import tempfile


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("--root",type=Path,default=Path.cwd())
args=parser.parse_args()
root=args.root.resolve()
package=Path(__file__).resolve().parent
if not (root/"3_NDVI_Seq2Seq_modelling/src/runExperiments.py").is_file():
    parser.error("Run inside ~/article or specify --root.")
expected=json.loads((package/"expected_original_sha256.json").read_text())
changed=[]
for name,old in expected.items():
    source=package/"payload"/name
    target=root/name
    if not source.is_file():
        raise FileNotFoundError(source)
    if target.is_symlink() or (target.exists() and not target.is_file()):
        raise RuntimeError(f"Unsafe target: {target}")
    if target.is_file() and digest(target)==digest(source):
        continue
    if old is not None and (not target.is_file() or digest(target)!=old):
        raise RuntimeError(f"Local file differs from reviewed version: {target}. Nothing changed; review/merge before installing.")
    if old is None and target.exists():
        raise RuntimeError(f"New script already exists with different content: {target}. Nothing changed.")
    changed.append((source,target))
if not changed:
    print("Patch already installed.")
    raise SystemExit(0)
backup=root/".vast_notebook_backup"/("infrastructure_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
for source,target in changed:
    if target.exists():
        previous=backup/target.relative_to(root)
        previous.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(target,previous)
for source,target in changed:
    target.parent.mkdir(parents=True,exist_ok=True)
    fd,temporary=tempfile.mkstemp(prefix=".install-",dir=target.parent)
    os.close(fd)
    try:
        shutil.copy2(source,temporary)
        if digest(Path(temporary))!=digest(source):
            raise RuntimeError(f"Checksum mismatch: {source}")
        os.replace(temporary,target)
    finally:
        Path(temporary).unlink(missing_ok=True)
print(f"Installed {len(changed)} infrastructure files. Backup: {backup}")
print("No scientific notebooks, data or models changed.")
