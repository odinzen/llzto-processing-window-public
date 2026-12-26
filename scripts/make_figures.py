"""Manuscript figures, drawn only from files in results/ (no numbers typed in here).

    python scripts/make_figures.py            # all figures
    python scripts/make_figures.py lithium    # one figure, by name

Writes figures/<name>.png (600 dpi) and figures/<name>.pdf. Captions live in the manuscript, so
nothing is written on the artwork beyond axes, legends and panel letters.
"""

import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"

ATMOSPHERES = {  # results label -> (legend label, color)
    "moist air, 2% H2O": ("Moist air, 2% H$_2$O", "#2a78d6"),
    "N2, 1e-6 bar O2, 0.1% H2O": ("N$_2$, 0.1% H$_2$O", "#1baf7a"),
    "dry air, 10 ppm H2O": ("Dry air, 10 ppm H$_2$O", "#eb6834"),
    "dry N2, 1e-6 bar O2, 5 ppm H2O": ("Dry N$_2$, 5 ppm H$_2$O", "#7b4fc9"),
}
DRY_NO_LIN = "dry air, 10 ppm H2O, no Li-N gases"
NASA = "NASA"
SQUIRES = "Squires 2020 (deficit 0.0025 at 1500 K)"
R, T_KEMS = 8.314462618, 1753.15
LITAO3_MEASURED = -93.74  # Sahu 2015, the reference the Li-Ta compounds are built on

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "axes.linewidth": 0.7,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "legend.frameon": False,
    "savefig.dpi": 600,
})


def save(fig, name):
    OUT.mkdir(exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"figures/{name}.png and .pdf")


def panel(ax, letter):
    ax.text(0.02, 0.97, letter, transform=ax.transAxes, fontweight="bold", va="top", ha="left")


def lithium():
    """Li in the gas over LLZTO at its Li-poor edge, and the share of the water the gas brings in that leaves as LiOH."""
    runs = pd.read_csv(RES / "v13_runs.csv")
    edge = runs[(runs.status == "ok") & (runs.run == "edge_sq")].copy()
    h_lioh = edge.p_LIOH_bar + 2 * edge.p_LI2O2H2_bar
    edge["water_taken"] = 100 * h_lioh / (h_lioh + 2 * edge.p_H2O_bar)
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw={"wspace": 0.28})
    for atm, (label, color) in ATMOSPHERES.items():
        sel = lambda nasa: edge[(edge.atmosphere == atm) & ((edge.LiOH_data == NASA) == nasa)].sort_values("T_C").set_index("T_C")
        ta, ta_alt = sel(True), sel(False)
        t = ta.index.intersection(ta_alt.index)
        for ax, col in ((a, "Li_in_gas_bar"), (b, "water_taken")):
            ax.fill_between(t, ta[col][t], ta_alt[col][t], color=color, alpha=0.18, lw=0)
            ax.plot(ta.index, ta[col], "-o", color=color, ms=3.2, mec="white", mew=0.5, lw=1.2)
    no_lin = edge[(edge.atmosphere == DRY_NO_LIN) & (edge.LiOH_data == NASA)].sort_values("T_C")
    a.plot(no_lin.T_C, no_lin.Li_in_gas_bar, ":", color=ATMOSPHERES["dry air, 10 ppm H2O"][1], lw=1.2)
    a.set_yscale("log")
    a.set_ylabel("Li in the gas at equilibrium (bar)")
    b.set_ylim(0, 100)
    b.set_ylabel("Water taken up as LiOH (%)")
    handles = [plt.Line2D([], [], color=c, lw=1.2, marker="o", ms=3.2, mec="white", mew=0.5, label=l)
               for l, c in ATMOSPHERES.values()]
    handles += [plt.Line2D([], [], color=ATMOSPHERES["dry air, 10 ppm H2O"][1], lw=1.2, ls=":",
                           label="Dry air, no Li–N gases")]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=6.0, handlelength=2.2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.24)
    for ax, letter in ((a, "a"), (b, "b")):
        ax.set_xlim(880, 1320)
        ax.set_xlabel("Temperature (°C)")
        panel(ax, letter)
    save(fig, "fig_lithium_in_gas")


def budget():
    """Gas volume that removes the 10 wt% excess, and garnet decomposed per liter once it is gone."""
    from budget import CALCINE_C, SINTER_C
    bud = pd.read_csv(RES / "lithium_budget_v13.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"wspace": 0.3})
    for atm, (label, color) in ATMOSPHERES.items():
        o = bud[bud.atmosphere == atm]
        nasa = o[o.LiOH_data == NASA].sort_values("T_C").set_index("T_C")
        alt = o[o.LiOH_data != NASA].sort_values("T_C").set_index("T_C")
        for ax, col, scale in ((a, "V1_assemblage_L_per_g", 1.0), (b, "decomposed_g_per_L", 1e3)):
            n, s_ = nasa[col].dropna() * scale, alt[col].dropna() * scale
            t = n.index.intersection(s_.index)
            ax.fill_between(t, n[t], s_[t], color=color, alpha=0.18, lw=0)
            ax.plot(n.index, n, "-o", color=color, ms=3.2, mec="white", mew=0.5, lw=1.2, label=label)
        li2o = nasa.V1_Li2O_L_per_g.dropna()
        a.plot(li2o.index, li2o, "--", color=color, lw=1.0)
    for ax in (a, b):
        ax.set_yscale("log")
        ax.set_xlim(880, 1320)
        ax.set_xlabel("Temperature (°C)")
        ax.plot([CALCINE_C, SINTER_C], [1, 1], "v", color="0.3", ms=5, clip_on=False,
                transform=ax.get_xaxis_transform(), zorder=4)
    a.set_ylabel("Gas to remove the excess (L g$^{-1}$)")
    a.set_ylim(top=1e5)
    b.set_ylabel("Garnet decomposed (mg L$^{-1}$)")
    handles = b.get_legend_handles_labels()[0] + [
        plt.Line2D([], [], color="k", lw=1.2, label="Excess in the calculated assemblage"),
        plt.Line2D([], [], color="k", lw=1.0, ls="--", label="Excess as Li$_2$O(s)")]
    fig.legend(handles=handles, loc="lower center", ncol=3, fontsize=6.0, handlelength=2.2, frameon=False,
               bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(bottom=0.27)
    for ax, letter in ((a, "a"), (b, "b")):
        panel(ax, letter)
    save(fig, "fig_lithium_budget")


def heldout():
    """Held-out checks on the Li-Ta oxides: KEMS Li2O activities and Li3TaO4 against calorimetry."""
    kems = pd.read_csv(RES / "heldout_li2o_activity_1753K.csv")
    dis = json.loads((RES / "mlip" / "li3tao4_disordered.json").read_text())
    anchors = json.loads((RES / "mlip" / "ta_anchors.json").read_text())
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 2.8), gridspec_kw={"wspace": 0.95, "width_ratios": [1, 0.9]})

    lo, hi = 3e-8, 1e-2
    a.plot([lo, hi], [lo, hi], "k-", lw=0.7)
    for f in (10, 0.1):
        a.plot([lo, hi], [lo * f, hi * f], "k:", lw=0.6)
    labels = {"LiTa3O8 + Ta2O5": "LiTa$_3$O$_8$ + Ta$_2$O$_5$", "LiTaO3 + LiTa3O8": "LiTaO$_3$ + LiTa$_3$O$_8$",
              "Li3TaO4 + LiTaO3": "Li$_3$TaO$_4$ + LiTaO$_3$"}
    key = []
    for n, (_, r) in enumerate(kems.sort_values("a_Li2O_model", ascending=False).iterrows(), 1):
        x, y = r.a_Li2O_from_pLi_Smorchkov2020, r.a_Li2O_model
        a.plot(x, y, "o", color="#2a78d6", ms=5, mec="white", mew=0.6, zorder=3)
        a.annotate(str(n), (x, y), xytext=(4, 4), textcoords="offset points", fontsize=7, ha="left", va="bottom")
        key.append(f"{n}  {labels[r.field_1753K]}")
    a.text(0.97, 0.04, "\n".join(key), transform=a.transAxes, fontsize=6.5, ha="right", va="bottom", linespacing=1.5)
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xlim(lo, hi)
    a.set_ylim(lo, hi)
    a.set_xlabel("$a$(Li$_2$O), Knudsen effusion at 1480 °C")
    a.set_ylabel("$a$(Li$_2$O), model")
    panel(a, "a")

    cal = dis["calorimetry_disordered_x0.5"]
    mace = [dis[m][f"annealed_{i}"]["dH_ox_kJ"] for m in ("MP-0", "MP-0b3", "MPA-0") for i in range(3)]
    ordered = anchors["LI3TAO4"]
    field = kems[kems.field_1753K == "Li3TaO4 + LiTaO3"].iloc[0]
    kems_needed = LITAO3_MEASURED + R * T_KEMS * math.log(field.a_Li2O_from_pLi_Smorchkov2020) / 1000
    rows = [
        ("Calorimetry, disordered", cal["linear_kJ"], cal["u_kJ"], "k"),
        ("MACE, disordered", float(np.mean(mace)), float(np.std(mace, ddof=1)), "#2a78d6"),
        ("MACE, ordered (in the model)", ordered["dH_ox_J_mol"] / 1000, ordered["u_J_mol"] / 1000, "#2a78d6"),
        ("Required by Knudsen field", kems_needed, None, "#eb6834"),
    ]
    for i, (name, v, u, color) in enumerate(rows):
        y = len(rows) - 1 - i
        b.errorbar(v, y, xerr=u, fmt="o" if u is not None else "D", color=color, ms=5, mec="white", mew=0.6,
                   capsize=2.5, lw=1.0, zorder=3)
        if name == "MACE, disordered":
            b.plot(mace, np.full(len(mace), y) + 0.18, "|", color=color, ms=6, mew=0.8)
    b.set_yticks(range(len(rows)))
    b.set_yticklabels([r[0] for r in rows][::-1])
    b.set_ylim(-0.6, len(rows) - 0.4)
    b.set_xlim(-262, -155)
    b.set_xlabel("Li$_3$TaO$_4$ formation enthalpy\nfrom the oxides (kJ mol$^{-1}$)")
    b.tick_params(axis="y", length=0, right=False)
    panel(b, "b")
    save(fig, "fig_heldout_li_ta")


def heat_capacity():
    """Garnet Cp: the model from phonons, measured expansion and Li arrangement, the database, and DSC."""
    cp = pd.read_csv(RES / "garnet_cp_model.csv")
    cp = cp[(cp.cell == "Li6.5Ta0.5") & (cp.T_K > 200)]
    meas = pd.read_csv(ROOT / "data" / "garnet_thermal_measured.csv")
    neises = meas[meas.source == "neises_2022"]
    molar_mass = 873.16  # g/mol, stated in Neises 2022
    fit = {q[-1]: v for q, v in zip(neises.quantity, neises.value.astype(float)) if q.startswith("Cp fit")}
    pts = neises[neises.quantity == "Cp"]
    t_max = pts.T_K.astype(float).max()
    c = lambda t: t - 273.15

    fig, ax = plt.subplots(figsize=(3.4, 2.8))
    ax.fill_between(c(cp.T_K), cp.Cp_model_low, cp.Cp_model_high, color="#2a78d6", alpha=0.18, lw=0)
    ax.plot(c(cp.T_K), cp.Cp_model, "-", color="#2a78d6", lw=1.2, label="First-principles model")
    inside = cp.T_K <= t_max
    ax.plot(c(cp.T_K[inside]), cp.Cp_database_v10[inside], "-", color="#eb6834", lw=1.2, label="Present description")
    ax.plot(c(cp.T_K[cp.T_K >= t_max]), cp.Cp_database_v10[cp.T_K >= t_max], "--", color="#eb6834", lw=1.2)
    t = np.linspace(300, t_max, 200)
    ax.plot(c(t), (fit["a"] + fit["b"] * t + fit["c"] / t**2) * molar_mass, "k:", lw=1.0, label="DSC fit, Neises 2022")
    ax.plot(c(pts.T_K.astype(float)), pts.value.astype(float) * molar_mass, "ko", ms=4, mec="white", mew=0.6,
            label="DSC, Neises 2022")
    ax.set_xlabel("Temperature (°C)")
    ax.set_ylabel("$C_p$ (J mol$^{-1}$ K$^{-1}$)")
    ax.set_xlim(0, 1300)
    ax.set_ylim(400, 760)
    ax.legend(loc="lower right", fontsize=6.5)
    save(fig, "fig_garnet_cp")


FIGURES = {"lithium": lithium, "budget": budget, "heldout": heldout, "cp": heat_capacity}

if __name__ == "__main__":
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()
