"""Load functions from the original notebooks in legacy/, so tests can compare old and new code."""

from __future__ import annotations

import json
from pathlib import Path

from gustnow.config import REPO_ROOT

LEGACY_DIR = REPO_ROOT / "legacy"
MAIN_NOTEBOOK = "tab_fnp_windgust_UnifiedModel_Hybrid_publication.ipynb"
LAG_NOTEBOOK = "NYSM_gust_lag_correlation.ipynb"


def cell_sources(notebook: str) -> list[str]:
    nb = json.loads((LEGACY_DIR / notebook).read_text())
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def load_functions(notebook: str, paths=None) -> dict:
    """Exec the notebook's import cell and every cell that defines functions.

    With `paths`, the hard-coded /home/chris data paths are redirected to the configured ones.
    """
    cells = cell_sources(notebook)
    source = "\n\n".join([cells[0]] + [c for c in cells[1:] if c.lstrip().startswith("def ")])
    if paths is not None:
        source = source.replace("'/home/chris/nysm_standard/'", repr(f"{paths.nysm_dir}/"))
        source = source.replace("'/home/chris/hrrr_data_parquet/'", repr(f"{paths.hrrr_dir}/"))
        neighbor_map = Path(paths.derived_dir) / "site_neighbor_map_20231231.pkl"
        source = source.replace("hrrr_dir + 'site_neighbor_map_20231231.pkl'", repr(str(neighbor_map)))
    namespace: dict = {}
    exec(compile(source, notebook, "exec"), namespace)
    return namespace


def cell_containing(notebook: str, text: str) -> str:
    return next(c for c in cell_sources(notebook) if text in c)
