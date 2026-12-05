"""Verify the downloadable notebook stays executable and matches source modules."""
import json
from pathlib import Path

import build_notebook


def test_notebook_matches_source_and_compiles():
    root = Path(__file__).resolve().parent
    before = (root / "SAR_Slick_Lab.ipynb").read_bytes()
    build_notebook.main()
    assert (root / "SAR_Slick_Lab.ipynb").read_bytes() == before
    notebook = json.loads(before)
    embedded = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"])
        if source.startswith("%%writefile "):
            header, source = source.split("\n", 1)
            embedded[header.split()[1]] = source
        compile(source, "notebook-cell", "exec")
    for name in build_notebook.MODULES:
        assert embedded[name] == (root / name).read_text(encoding="utf-8-sig")
