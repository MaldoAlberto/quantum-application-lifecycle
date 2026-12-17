"""Execute pipeline.ipynb in place with nbclient (run: python run_pipeline.py)."""
import os
os.chdir(os.path.dirname(os.path.abspath(__file__)))  # run from any directory

import nbformat
from nbclient import NotebookClient

nb = nbformat.read("pipeline.ipynb", as_version=4)
NotebookClient(nb, timeout=1200, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
# Drop the harmless macOS linker warning that Catalyst prints on every compile
# ("... built for newer 'macOS' version (28.0) ..."); keep all other output.
for cell in nb.cells:
    if cell.cell_type != "code":
        continue
    kept = []
    for out in cell.get("outputs", []):
        if out.output_type == "stream" and out.name == "stderr":
            lines = [l for l in out.text.splitlines(True) if "built for newer" not in l and l.strip()]
            if not lines:
                continue
            out.text = "".join(lines)
        kept.append(out)
    cell.outputs = kept
nbformat.write(nb, "pipeline.ipynb")
print("executed pipeline.ipynb")
