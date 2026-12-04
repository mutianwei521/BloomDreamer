"""Re-draw every figure of the paper from the archived result files.

    python -I scripts/figures/make_all.py

Writes PNG (600 dpi) to docs/figures/ and vector PDF to docs/figures/vector/.
"""
import runpy
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIGS = [
    "make_fig1_architecture", "make_fig2_baselines", "make_fig3_design",
    "make_fig4_domain_adapt", "make_fig5_verification",
    "make_figS5_world_model", "make_figS6_continuation", "make_figS7_patrol",
    "make_toc",
]

if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    warnings.simplefilter("error")          # any glyph / overflow warning is a defect
    for name in FIGS:
        print(f"--- {name}")
        runpy.run_path(str(HERE / f"{name}.py"), run_name="__main__")
    print("all figures done")
