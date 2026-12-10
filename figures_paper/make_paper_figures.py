"""make_paper_figures.py - makes every paper figure with ONE read of the data.

    python3 make_paper_figures.py ../cross_results_v8 paper_figures_out

Writes everything into a NEW folder (it refuses to write into an existing one). Each figure script also runs on
its own (python3 <script>.py ../cross_results_v8, writing into the current folder); this just saves reading the
data eight times. Invalid answers count as wrong in every figure.

| paper   | script                            | files (+ .pdf next to every .png)                                  |
|---------|-----------------------------------|--------------------------------------------------------------------|
| Fig. 2  | fig2_baseline_self.py             | figure2_baseline_self_invalid_wrong.png/.csv                       |
| Fig. 3  | fig_size_asymmetry.py             | figure2_acc_delta_v1[_flips]_invalid_wrong.png, .csv               |
| Fig. 4b | fig_family_affinity.py            | figure3_final_clean[_flips]_invalid_wrong.png, .csv                |
| Fig. 6  | fig_thinker.py                    | figure4_acc_delta_v2[_flips]_invalid_wrong.png, .csv               |
| Fig. 7  | fig_style.py                      | figure5_extra_boss[_flips]_invalid_wrong.png, .csv                 |
| Fig. 8  | fig_language.py                   | figure_lang_comparison_style2[_flips]_invalid_wrong.png, .csv      |
| Fig. 9  | fig_self_vs_others.py             | figure8_self_vs_others[_flips]_invalid_wrong.png, .csv             |
| ref.    | fig2_baseline_self_by_dataset.py  | figure2_baseline_self_by_dataset_invalid_wrong.png/.csv            |
(fig2_baseline_self*.py write PNG + CSV only, as before.)
"""
import importlib
import os
import sys

JOBS = [
    ("fig2_baseline_self", "generate_figure_2"),
    ("fig_size_asymmetry", "generate"),
    ("fig_family_affinity", "generate"),
    ("fig_thinker", "generate"),
    ("fig_style", "generate"),
    ("fig_language", "generate"),
    ("fig_self_vs_others", "generate"),
    ("fig2_baseline_self_by_dataset", "generate_by_dataset"),
]
BASELINE_SCRIPTS = {"fig2_baseline_self", "fig2_baseline_self_by_dataset"}  # unchanged; they take a mode


def main(data_dir, out_dir):
    if os.path.exists(out_dir):
        raise SystemExit(f"{out_dir} exists; choose a new folder (nothing is overwritten)")
    data_dir = os.path.abspath(data_dir)
    funcs = [(name, getattr(importlib.import_module(name), fn)) for name, fn in JOBS]
    os.makedirs(out_dir)
    os.chdir(out_dir)  # every script writes into the current folder
    failed = []
    for name, fn in funcs:
        print(f"\n=== {name} ===")
        try:
            fn(data_dir, "invalid_wrong") if name in BASELINE_SCRIPTS else fn(data_dir)
        except Exception as e:  # one broken figure should not stop the others
            print(f"FAILED: {type(e).__name__}: {e}")
            failed.append(name)
    print(f"\nfigures in {os.getcwd()}")
    if failed:
        raise SystemExit("failed: " + ", ".join(failed))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    main(sys.argv[1], sys.argv[2])
