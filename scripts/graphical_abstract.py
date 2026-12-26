"""Graphical abstract, drawn from results/ only: gas data tested, lithium in the gas, lithium budget.

    python scripts/graphical_abstract.py

Writes figures/graphical_abstract.png (Elsevier asks for at least 1328 x 531 px) and .pdf. The art
carries panel titles and labels only; the finding belongs in the manuscript.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, OUT = ROOT / "results", ROOT / "figures"
ATM = {  # results label -> (short label, colour)
    "moist air, 2% H2O": ("moist air", "#2a78d6"),
    "N2, 1e-6 bar O2, 0.1% H2O": ("N$_2$", "#1baf7a"),
    "dry air, 10 ppm H2O": ("dry air", "#eb6834"),
}
GROUPS = [  # (label, reaction, sources); the mass spectrometric LiOH data as recalculated by Gurvich et al. 1996
    ("Li$_2$O(g)", "Li2O(s) = Li2O(g)", ("kudo_1978", "ikeda_1979")),
    ("LiOH(g)\nover Li$_2$O(s)", "Li2O(s) + H2O(g) = 2LiOH(g)", ("berkowitz_1960", "berkowitz_1960_gurvich", "tetenbaum_1984a")),
    ("LiOH(g)\nin flames", "Li(g) + H2O(g) = LiOH(g) + H(g)", ("jensen_1966", "cotton_1969", "kelly_1971")),
]

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "DejaVu Sans"], "font.size": 11,
                     "axes.linewidth": 1.0, "xtick.direction": "in", "ytick.direction": "in"})


def gas_data(ax):
    vap = pd.read_csv(RES / "vaporization_summary.csv")
    vap = vap[vap.isotope == "H"]
    ax.axhline(0, color="k", lw=0.8)
    for i, (label, reaction, sources) in enumerate(GROUPS):
        rows = vap[(vap.reaction == reaction) & vap.source.isin(sources)]
        x = i + (pd.Series(range(len(rows))) - (len(rows) - 1) / 2) * 0.12
        ax.plot(x, rows.NASA_mean_kJ, "o", color="k", ms=7)
    ax.set_xticks(range(len(GROUPS)), [g[0] for g in GROUPS])
    ax.set_xlim(-0.6, len(GROUPS) - 0.4)
    ax.set_ylabel("NASA minus measured $\\Delta G$ (kJ mol$^{-1}$)")
    ax.set_title("Gas data tested", fontweight="bold")


def lithium(ax):
    v = pd.read_csv(RES / "v13_runs.csv")
    v = v[(v.run == "edge_sq") & (v.status == "ok")]
    for atm, (label, colour) in ATM.items():
        nasa = v[(v.atmosphere == atm) & (v.LiOH_data == "NASA")].sort_values("T_C")
        solid = v[(v.atmosphere == atm) & (v.LiOH_data != "NASA")].sort_values("T_C")
        ax.fill_between(nasa.T_C, nasa.Li_in_gas_bar, solid.Li_in_gas_bar.values, color=colour, alpha=0.25, lw=0)
        ax.plot(nasa.T_C, nasa.Li_in_gas_bar, "-", color=colour, lw=2)
        # bands lie above the lines; moist air is labelled over its band, the others under their lines
        at = (solid if label == "moist air" else nasa).set_index("T_C").Li_in_gas_bar
        y = (at.loc[1100] * at.loc[1200]) ** 0.5
        ax.text(1150, y * 1.5 if label == "moist air" else y / 2.4, label, color=colour, ha="right",
                va="bottom" if label == "moist air" else "top")
    ax.set_yscale("log")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Li in the gas over LLZTO (bar)")
    ax.set_title("Lithium carried by the gas", fontweight="bold")


def budget(ax):
    b = pd.read_csv(RES / "lithium_budget_v13.csv").rename(columns={"V1_assemblage_L_per_g": "strip_L_per_g"})
    for atm, (label, colour) in ATM.items():
        nasa = b[(b.atmosphere == atm) & (b.LiOH_data == "NASA")].sort_values("T_C")
        solid = b[(b.atmosphere == atm) & (b.LiOH_data != "NASA")].sort_values("T_C")
        ax.fill_between(nasa.T_C, nasa.strip_L_per_g, solid.strip_L_per_g.values, color=colour, alpha=0.25, lw=0)
        ax.plot(nasa.T_C, nasa.strip_L_per_g, "-", color=colour, lw=2)
        # bands lie below the lines; moist air is labelled under its band, the others over their lines
        at = (solid if label == "moist air" else nasa).set_index("T_C").strip_L_per_g
        y = (at.loc[1100] * at.loc[1200]) ** 0.5
        ax.text(1150, y / 1.6 if label == "moist air" else y * 1.7, label, color=colour,
                ha="right" if label == "moist air" else "left",
                va="top" if label == "moist air" else "bottom")
    ax.set_yscale("log")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("Gas per gram (L g$^{-1}$)")
    ax.set_title("Gas to remove a 10 wt% excess", fontweight="bold")


def main():
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.4), gridspec_kw={"wspace": 0.55})
    for ax, draw in zip(axes, (gas_data, lithium, budget)):
        draw(ax)
        ax.tick_params(which="both", top=True, right=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.16, top=0.91)
    for a, b in zip(axes[:-1], axes[1:]):
        x0, x1 = a.get_position().x1, b.get_position().x0
        y = (a.get_position().y0 + a.get_position().y1) / 2
        fig.patches.append(matplotlib.patches.FancyArrowPatch(
            (x0 + 0.012, y), (x0 + 0.012 + 0.025, y), transform=fig.transFigure,
            arrowstyle="-|>", mutation_scale=22, lw=3, color="0.25"))
        assert x1 - x0 > 0.06, "no room for the arrow"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"graphical_abstract.{ext}", dpi=300, metadata={"Software": None} if ext == "png" else None)
    print("figures/graphical_abstract.png and .pdf")


if __name__ == "__main__":
    main()
