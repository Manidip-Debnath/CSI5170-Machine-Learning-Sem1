"""Execute a notebook cell by cell in ONE kernel, logging status/time per cell; stop at the first error (or continue with --keep-going)."""
import sys, time, argparse, traceback, nbformat
from nbclient import NotebookClient
from nbclient.exceptions import CellExecutionError

ap = argparse.ArgumentParser()
ap.add_argument("nb"); ap.add_argument("out"); ap.add_argument("--cwd", default="."); ap.add_argument("--keep-going", action="store_true")
ap.add_argument("--upto", type=int, default=10**9, help="run cells with index < upto"); ap.add_argument("--timeout", type=int, default=7200)
a = ap.parse_args()
nb = nbformat.read(a.nb, as_version=4)
cl = NotebookClient(nb, timeout=a.timeout, kernel_name="python3", resources={"metadata": {"path": a.cwd}}, allow_errors=False)
t_start = time.time(); n_err = 0
with cl.setup_kernel():
    for i, cell in enumerate(nb.cells):
        if i >= a.upto: break
        if cell.cell_type != "code": continue
        t0 = time.time(); first = (cell.source.strip().splitlines() or [""])[0][:70]
        try:
            cl.execute_cell(cell, i); status = "ok"
        except CellExecutionError as e:
            status = "ERROR"; n_err += 1
            err = [o for o in cell.get("outputs", []) if o.get("output_type") == "error"]
            msg = (err[-1]["ename"] + ": " + err[-1]["evalue"]) if err else str(e)[-400:]
            print(f"[{i:3d}] ERROR after {time.time()-t0:5.1f}s | {first}\n      {msg[:600]}", flush=True)
            if not a.keep_going:
                nbformat.write(nb, a.out); sys.exit(1)
            continue
        print(f"[{i:3d}] {status} {time.time()-t0:7.1f}s | {first}", flush=True)
        nbformat.write(nb, a.out)
nbformat.write(nb, a.out)
print(f"FINISHED: errors={n_err} total={(time.time()-t_start)/60:.1f} min", flush=True)
sys.exit(1 if n_err else 0)
