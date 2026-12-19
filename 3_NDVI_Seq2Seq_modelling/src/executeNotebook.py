"""Execute genuine Jupyter cells, keeping an atomic, per-run notebook journal."""
from pathlib import Path
import argparse
import base64
import copy
import json
import os
import signal
import sys
import tempfile
import time
from datetime import datetime, timezone

import nbformat
from nbclient import NotebookClient
from jupyter_client import AsyncKernelManager
from jupyter_client.kernelspec import KernelSpecManager

MODULE = "3_NDVI_Seq2Seq_modelling"
BOOTSTRAP = """# Infrastructure only: render the real figures for notebook and article files.
from matplotlib_inline.backend_inline import set_matplotlib_formats, InlineBackend
InlineBackend.instance().figure_formats = {'png', 'pdf'}
InlineBackend.instance().print_figure_kwargs = {'bbox_inches': 'tight', 'dpi': 300}
set_matplotlib_formats('png', 'pdf')
"""


def atomicBytes(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".nb-save-", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def utc():
    return datetime.now(timezone.utc).isoformat()


class JournalClient(NotebookClient):
    def __init__(self, notebook, destination, figureDirectory, specs, **kwargs):
        super().__init__(notebook, **kwargs)
        self.destination = destination
        self.figureDirectory = figureDirectory
        self.specs = specs
        self.state = "RUNNING"
        self.started = utc()
        self.lastSave = 0
        self.active = None
        self.kernelPid = None

    def create_kernel_manager(self):
        self.km = AsyncKernelManager(
            kernel_name=self.kernel_name, transport="ipc",
            ip=str(self.specs / "kernel-ipc"), connection_file=str(self.specs / "connection.json"),
            kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(self.specs)]),
        )
        return self.km

    async def async_start_new_kernel(self, **kwargs):
        await super().async_start_new_kernel(**kwargs)
        self.kernelPid = self.km.provisioner.pid

    def stop_group(self):
        # Jupyter kernels have their own process group; GPU workers inherit it.
        # Do not signal any other process group.
        pid = self.kernelPid
        if pid is not None:
            try:
                if os.getpgid(pid) == pid:
                    os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass

    def checkpoint(self):
        saved = copy.deepcopy(self.nb)
        # Omit the infrastructure bootstrap cell: the stored scientific source is unchanged.
        saved.cells = saved.cells[1:]
        saved.metadata["vast_execution"] = {
            "status": self.state, "started_utc": self.started, "updated_utc": utc(),
            "active_cell": self.active, "executor": "nbclient",
            "figure_formats": ["png", "pdf"], "figure_dpi": 300,
        }
        atomicBytes(self.destination, nbformat.writes(saved).encode("utf-8"))
        self.lastSave = time.monotonic()

    def figures(self, cell, index):
        for j, output in enumerate(cell.get("outputs", []), 1):
            data = output.get("data", {})
            for mime, ext in (("image/png", "png"), ("application/pdf", "pdf"),
                              ("image/svg+xml", "svg")):
                if mime not in data:
                    continue
                value = data[mime]
                if isinstance(value, list):
                    value = "".join(value)
                raw = value.encode("utf-8") if ext == "svg" else base64.b64decode(value)
                atomicBytes(self.figureDirectory / f"cell_{index:02d}_output_{j:02d}.{ext}", raw)

    def process_message(self, msg, cell, cell_index):
        result = super().process_message(msg, cell, cell_index)
        kind = msg.get("msg_type") or msg.get("header", {}).get("msg_type")
        if kind == "stream":
            content = msg["content"]
            print(content.get("text", ""), end="", flush=True,
                  file=sys.stderr if content.get("name") == "stderr" else sys.stdout)
        if cell_index > 0 and time.monotonic() - self.lastSave >= 30:
            self.checkpoint()
        return result

    async def async_execute_cell(self, cell, cell_index, *args, **kwargs):
        if cell_index > 0 and cell.cell_type == "code" and cell.source.strip():
            self.active = cell_index - 1
            print(f"\n--- Notebook cell {self.active} ---", flush=True)
            self.checkpoint()
        try:
            return await super().async_execute_cell(cell, cell_index, *args, **kwargs)
        finally:
            if cell_index > 0 and cell.cell_type == "code":
                self.figures(cell, cell_index - 1)
                self.checkpoint()


def validate_completed(nb, path):
    cells = [c for c in nb.cells if c.cell_type == "code" and c.source.strip()]
    if not cells or any(c.execution_count is None for c in cells):
        raise RuntimeError(f"Incomplete notebook: {path}")
    if any(o.output_type == "error" for c in cells for o in c.outputs):
        raise RuntimeError(f"Notebook contains errors: {path}")


def executeNotebook(path, archive=None, root=None):
    path = Path(path).resolve()
    root = Path(root or os.environ.get("ARTICLE_ROOT") or Path(__file__).resolve().parents[2]).resolve()
    archive = Path(archive or os.environ.get("ARTICLE_NOTEBOOK_RESULTS") or
                   root / ".notebook_runs" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")).resolve()
    relative = path.relative_to(root)
    if relative.parts[0] not in (MODULE, "2_Satellite_data_preparation"):
        raise ValueError("Notebook must belong to the module")
    destination = archive / relative
    if destination.exists():
        raise FileExistsError(f"Run notebook already exists: {destination}")
    figureDirectory = destination.parent / "figures" / path.stem
    nb = nbformat.read(path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
            cell.metadata.pop("execution", None)
    nb.metadata.pop("widgets", None)
    nb.metadata.pop("vast_execution", None)
    nb.cells.insert(0, nbformat.v4.new_code_cell(BOOTSTRAP))
    with tempfile.TemporaryDirectory(prefix="article-kernel-") as tmp:
        specs = Path(tmp)
        spec = specs / "article-execution"
        spec.mkdir()
        (spec / "kernel.json").write_text(json.dumps({
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Article execution", "language": "python",
        }))
        client = JournalClient(nb, destination, figureDirectory, specs,
                               kernel_name="article-execution", timeout=None,
                               startup_timeout=120, allow_errors=False, force_raise_errors=True,
                               coalesce_streams=True, record_timing=True)
        def terminate(signum, frame):
            client.stop_group()
            raise SystemExit(128 + signum)
        previous = {s: signal.signal(s, terminate) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            client.checkpoint()
            env = dict(os.environ, MPLBACKEND="module://matplotlib_inline.backend_inline",
                       ARTICLE_ROOT=str(root), PYTHONUNBUFFERED="1")
            client.execute(cwd=str(path.parent if relative.parts[0] == "2_Satellite_data_preparation" else root), env=env)
            validate_completed(nbformat.v4.new_notebook(cells=nb.cells[1:]), path)
            client.state = "COMPLETE"
            client.active = None
        except BaseException:
            client.state = "FAILED"
            client.stop_group()
            raise
        finally:
            try:
                client.checkpoint()
            finally:
                for s, handler in previous.items():
                    signal.signal(s, handler)
    print(f"Executed notebook saved: {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebook")
    parser.add_argument("--archive", required=True)
    parser.add_argument("--root")
    args = parser.parse_args()
    executeNotebook(args.notebook, args.archive, args.root)
