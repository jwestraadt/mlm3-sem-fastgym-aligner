"""Figure of the report: exact success against the image budget.

    python solver/report/make_figures.py

The numbers are the held-out results quoted in REPORT.md (every lattice start of every held-out volume).
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

CAPS = [6, 8, 10, 12, 15, 20, 25, 50]
SERIES = [  # label, values (%), colour (Okabe-Ito), line style, marker
    ("This work, new specimens (5-fold)", [39.9, 60.4, 75.4, 82.6, 87.9, 90.5, 92.2, 92.7], "#0072B2", "-", "o"),
    ("This work, new acquisition days", [17.7, 30.3, 50.4, 66.3, 78.7, 85.7, 88.3, 89.6], "#0072B2", "--", "s"),
    ("SEM-FASTGym RL agent", [0.0, 0.3, 1.8, 6.1, 19.1, 46.2, 63.7, 77.1], "#D55E00", "-", "^"),
    ("Quadratic line search", [0.0, 0.0, 0.2, 0.2, 0.2, 11.2, 11.2, 78.6], "#009E73", "-", "D"),
    ("Imitation learning (augmented)", [3.0, 10.3, 21.2, 30.2, 38.2, 42.5, 43.5, 44.5], "#7F7F7F", "-", "v"),
]


def main() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.0), dpi=200)
    for label, y, colour, ls, mk in SERIES:
        ax.plot(CAPS, y, ls, color=colour, marker=mk, ms=4, lw=1.6, label=label)
    ax.set_xscale("log")
    ax.set_xticks(CAPS)
    ax.set_xticklabels([str(c) for c in CAPS])
    ax.minorticks_off()
    ax.set_ylim(0, 100)
    ax.set_xlabel("Image budget (images per alignment, start image included)")
    ax.set_ylabel("Exact success (%)")
    ax.grid(True, color="#DDDDDD", lw=0.6)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1.01, 0.5))
    fig.tight_layout()
    out = Path(__file__).resolve().parent / "figs"
    out.mkdir(exist_ok=True)
    fig.savefig(out / "success_vs_budget.png")
    print(out / "success_vs_budget.png")


if __name__ == "__main__":
    main()
