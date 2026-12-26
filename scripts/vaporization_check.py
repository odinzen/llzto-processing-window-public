"""Test the NASA and JANAF lithium gas data against measured Li2O and LiOH vaporization equilibria.

For every measured point the residual is dG = dG_database - dG_measured (kJ/mol), with
dG_measured = -RT ln K and K converted to the 1 bar standard state. A constant residual is an
enthalpy error; a residual that drifts with T is an entropy error.

Usage: python scripts/vaporization_check.py <gas-thermo-lithium folder> [out folder]
"""
import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from thermo_sources import R, Janaf, Nasa9

CAL = 4.184
ATM = 1.01325  # bar
GURVICH_K_FACTOR = 0.09

# Species name in NASA thermo.inp and the JANAF table code.
SPECIES = {
    "Li2O(s)": ("Li2O(cr)", "Li-014"),
    "Li": ("Li", "Li-005"),
    "LiO": ("LiO", "Li-011"),
    "Li2O": ("Li2O", "Li-017"),
    "Li2O2": ("Li2O2", "Li-019"),
    "LiOH": ("LiOH", "H-021"),
    "(LiOH)2": ("Li2O2H2", "H-055"),
    "O2": ("O2", "O-029"),
    "H2O": ("H2O", "H-064"),
    "H": ("H", "H-001"),
}


@dataclass(frozen=True)
class Reaction:
    key: str
    label: str
    nu: dict          # stoichiometry, products positive
    tests: str        # which species' data the residual isolates

    @property
    def dn_gas(self):
        return sum(v for k, v in self.nu.items() if k != "Li2O(s)")


REACTIONS = [
    Reaction("sub", "Li2O(s) = Li2O(g)", {"Li2O(s)": -1, "Li2O": 1}, "Li2O(g) relative to the solid"),
    Reaction("dec", "Li2O(s) = 2Li(g) + 1/2 O2(g)", {"Li2O(s)": -1, "Li": 2, "O2": 0.5},
             "the solid (Li and O2 are reference data)"),
    Reaction("atm", "Li2O(g) = 2Li(g) + 1/2 O2(g)", {"Li2O": -1, "Li": 2, "O2": 0.5},
             "dfG of Li2O(g), independent of the solid"),
    Reaction("lio", "Li2O(s) = Li(g) + LiO(g)", {"Li2O(s)": -1, "Li": 1, "LiO": 1}, "LiO(g)"),
    Reaction("per", "LiO(g) + Li2O(g) = Li(g) + Li2O2(g)",
             {"LiO": -1, "Li2O": -1, "Li": 1, "Li2O2": 1}, "Li2O2(g) given LiO and Li2O"),
    Reaction("hyd", "Li2O(s) + H2O(g) = 2LiOH(g)", {"Li2O(s)": -1, "H2O": -1, "LiOH": 2},
             "LiOH(g)"),
    Reaction("dim", "2LiOH(g) = (LiOH)2(g)", {"LiOH": -2, "(LiOH)2": 1}, "(LiOH)2(g) given LiOH"),
    Reaction("fla", "Li(g) + H2O(g) = LiOH(g) + H(g)", {"Li": -1, "H2O": -1, "LiOH": 1, "H": 1},
             "LiOH(g) at flame temperatures"),
]
BY_LABEL = {r.label.replace(" ", ""): r for r in REACTIONS}


# How each transcribed quantity becomes ln K (standard state as published).
LN_K = {"-RlnK": lambda v: -v * CAL / R, "RlnK": lambda v: v * CAL / R,
        "log10K": lambda v: v * math.log(10), "K": math.log}


@dataclass
class Point:
    source: str
    reaction: Reaction
    T: float
    lnK_bar: float
    isotope: str
    run: str


def measured_points(csv_path):
    """Turn the transcribed table into ln K (1 bar standard state) per reaction."""
    pts = []
    for row in csv.DictReader(open(csv_path, encoding="utf-8")):
        T, src, iso, run = float(row["T_K"]), row["source"], row["isotope"] or "H", row["run"]
        if row["quantity"] == "logp_Li|logp_Li2O|logp_O2":
            li, li2o, o2 = (float(x) * math.log(10) - math.log(1e5) if x else None
                            for x in row["value"].split("|"))
            if li2o is not None:
                pts.append(Point(src, BY_LABEL["Li2O(s)=Li2O(g)"], T, li2o, iso, run))
            if li is not None and o2 is not None:
                pts.append(Point(src, BY_LABEL["Li2O(s)=2Li(g)+1/2O2(g)"], T, 2 * li + 0.5 * o2, iso, run))
                if li2o is not None:
                    pts.append(Point(src, BY_LABEL["Li2O(g)=2Li(g)+1/2O2(g)"], T,
                                     2 * li + 0.5 * o2 - li2o, iso, run))
            continue
        # Berkowitz writes the dimer as Li2(OH)2.
        rx = BY_LABEL[row["reaction"].replace(" ", "").replace("Li2(OH)2", "(LiOH)2")]
        v = float(row["value"])
        lnK_atm = LN_K[row["quantity"]](v)
        pts.append(Point(src, rx, T, lnK_atm + rx.dn_gas * math.log(ATM), iso, run))
        if src == "berkowitz_1960" and rx.key == "hyd":
            # Gurvich et al. 1996 recalculated these LiOH pressures with an ionization cross-section
            # ratio of 1.1:4.1, multiplying every equilibrium constant of this reaction by 0.09.
            pts.append(Point(src + "_gurvich", rx, T, pts[-1].lnK_bar + math.log(GURVICH_K_FACTOR), iso, run))
    return pts


class Database:
    def __init__(self, name, gfun):
        self.name, self.gfun = name, gfun

    def dG(self, rx, T):
        return sum(v * self.gfun(sp, T) for sp, v in rx.nu.items())


def databases(store):
    nasa = Nasa9(store / "NASA_CEA_thermo.inp")
    janaf = {sp: Janaf(store / f"JANAF_{code}.txt") for sp, (_, code) in SPECIES.items()}
    return [Database("NASA", lambda sp, T: nasa.G(SPECIES[sp][0], T)),
            Database("JANAF", lambda sp, T: janaf[sp].G(T))]


def main():
    store = Path(sys.argv[1])
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("results")
    out.mkdir(exist_ok=True)
    here = Path(__file__).resolve().parent
    pts = measured_points(here.parent / "data" / "vaporization_measured.csv")
    dbs = databases(store)

    rows = []
    for p in pts:
        dg_meas = -R * p.T * p.lnK_bar
        for db in dbs:
            resid = (db.dG(p.reaction, p.T) - dg_meas) / 1000
            rows.append(dict(source=p.source, run=p.run, reaction=p.reaction.label, T_K=p.T,
                             isotope=p.isotope, database=db.name, dG_meas_kJ=dg_meas / 1000,
                             residual_kJ=resid, log10_K_db_over_meas=-resid * 1000 / (R * p.T * math.log(10))))
    with open(out / "vaporization_residuals.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    summary = []
    print(f"{'reaction':38} {'source':15} {'iso':3} {'n':>3} {'T range':>11}  "
          f"{'NASA mean+-sd':>14} {'JANAF mean+-sd':>15}  (kJ/mol; slope term dS in J/mol K)")
    groups = {}
    for r in rows:
        groups.setdefault((r["reaction"], r["source"], r["isotope"]), []).append(r)
    for (rx, src, iso), g in groups.items():
        line = f"{rx:38} {src:15} {iso:3}"
        stats = {}
        for dbn in ("NASA", "JANAF"):
            sel = [r for r in g if r["database"] == dbn]
            T = np.array([r["T_K"] for r in sel])
            d = np.array([r["residual_kJ"] for r in sel])
            # Residual = dH_err - T dS_err; a fit over a few hundred K separates them only roughly.
            slope = np.polyfit(T, d, 1)[0] * -1000 if len(T) > 2 and np.ptp(T) > 50 else math.nan
            stats[dbn] = (d.mean(), d.std(ddof=1) if len(d) > 1 else math.nan, slope,
                          np.mean([r["log10_K_db_over_meas"] for r in sel]))
        n = len(g) // 2
        Ts = [r["T_K"] for r in g]
        line += f" {n:3d} {min(Ts):5.0f}-{max(Ts):5.0f}  "
        line += "  ".join(f"{stats[k][0]:6.1f} +- {stats[k][1]:4.1f}" for k in ("NASA", "JANAF"))
        print(line)
        summary.append(dict(reaction=rx, source=src, isotope=iso, n=n, T_min=min(Ts), T_max=max(Ts),
                            **{f"{k}_{q}": v for k in ("NASA", "JANAF")
                               for q, v in zip(("mean_kJ", "sd_kJ", "dS_err_JmolK", "log10_K_ratio"),
                                               stats[k])}))
    with open(out / "vaporization_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]), lineterminator="\n")
        w.writeheader()
        for s in summary:
            w.writerow({k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in s.items()})

    plot_residuals(rows, out / "vaporization_residuals.png")
    processing_pressures(dbs, out / "processing_pressures.csv")


PANELS = [
    ("Li2O(s) = Li2O(g)", r"Li$_2$O(s) = Li$_2$O(g)"),
    ("Li2O(s) + H2O(g) = 2LiOH(g)", r"Li$_2$O(s) + H$_2$O(g) = 2LiOH(g)"),
    ("Li(g) + H2O(g) = LiOH(g) + H(g)", r"Li(g) + H$_2$O(g) = LiOH(g) + H(g), Flames"),
    ("2LiOH(g) = (LiOH)2(g)", r"2LiOH(g) = (LiOH)$_2$(g)"),
    ("Li2O(s) = 2Li(g) + 1/2 O2(g)", r"Li$_2$O(s) = 2Li(g) + 1/2 O$_2$(g)"),
]
DB_COLOR = {"NASA": "#4f8fd6", "JANAF": "#e0413a"}
SOURCE_MARK = {("kudo_1978", "H"): "o", ("ikeda_1979", "H"): "s", ("berkowitz_1960", "H"): "^",
               ("berkowitz_1960", "D"): "v", ("tetenbaum_1984a", "H"): "D",
               ("berkowitz_1960_gurvich", "H"): "<", ("berkowitz_1960_gurvich", "D"): ">",
               ("jensen_1966", "H"): "P", ("cotton_1969", "H"): "X", ("kelly_1971", "H"): "*"}
SOURCE_LABEL = {("kudo_1978", "H"): "Kudo 1978", ("ikeda_1979", "H"): "Ikeda 1979",
                ("berkowitz_1960", "H"): r"Berkowitz 1960, H$_2$O", ("berkowitz_1960", "D"): r"Berkowitz 1960, D$_2$O",
                ("tetenbaum_1984a", "H"): "Tetenbaum 1984",
                ("berkowitz_1960_gurvich", "H"): r"Berkowitz 1960, H$_2$O, Gurvich correction",
                ("berkowitz_1960_gurvich", "D"): r"Berkowitz 1960, D$_2$O, Gurvich correction",
                ("jensen_1966", "H"): "Jensen 1966", ("cotton_1969", "H"): "Cotton 1969", ("kelly_1971", "H"): "Kelly 1971 (fit)"}


def plot_residuals(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(3, 2, figsize=(9, 10), sharex=False)
    used = set()
    for ax, (rx, title) in zip(axes.flat, PANELS):
        sel = [r for r in rows if r["reaction"] == rx]
        for r in sel:
            key = (r["source"], r["isotope"])
            used.add(key)
            filled = r["database"] == "NASA"
            ax.plot(r["T_K"], r["residual_kJ"], SOURCE_MARK[key], ms=5, mec=DB_COLOR[r["database"]],
                    mfc=DB_COLOR[r["database"]] if filled else "none", mew=1.1)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(r"$T$ (K)")
    handles = [Line2D([], [], ls="", marker="o", mfc=DB_COLOR["NASA"], mec=DB_COLOR["NASA"], label="NASA"),
               Line2D([], [], ls="", marker="o", mfc="none", mec=DB_COLOR["JANAF"], label="JANAF")]
    handles += [Line2D([], [], ls="", marker=SOURCE_MARK[k], mfc="none", mec="k", label=SOURCE_LABEL[k])
                for k in SOURCE_MARK if k in used]
    spare = axes.flat[len(PANELS)]
    spare.axis("off")
    spare.legend(handles=handles, loc="center", ncol=2, fontsize=8, frameon=False)
    fig.supylabel(r"$\Delta_r G$(database) $-$ $\Delta_r G$(measured) (kJ mol$^{-1}$)", fontsize=10)
    fig.suptitle(r"Open Gas Data Against Measured Li$_2$O and LiOH Vaporization Equilibria", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=200)
    plt.close(fig)


def processing_pressures(dbs, path):
    """Partial pressures over pure Li2O(s) (activity 1, an upper bound for the garnet) in moist air."""
    out = []
    for T in (1373.15, 1473.15, 1523.15):
        for p_h2o in (0.001, 0.02):
            p_o2 = 0.21
            for db in dbs:
                def K(label):
                    return math.exp(-db.dG(BY_LABEL[label], T) / (R * T))
                p_lioh = math.sqrt(K("Li2O(s)+H2O(g)=2LiOH(g)") * p_h2o)
                p = {"LiOH": p_lioh,
                     "(LiOH)2": K("2LiOH(g)=(LiOH)2(g)") * p_lioh**2,
                     "Li2O": K("Li2O(s)=Li2O(g)"),
                     "Li": math.sqrt(K("Li2O(s)=2Li(g)+1/2O2(g)") / p_o2**0.5)}
                li_total = p["LiOH"] + 2 * p["(LiOH)2"] + 2 * p["Li2O"] + p["Li"]
                out.append(dict(T_C=round(T - 273.15), p_H2O_bar=p_h2o, p_O2_bar=p_o2, database=db.name,
                                **{f"p_{k}_bar": v for k, v in p.items()}, Li_atoms_in_gas_bar=li_total))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0]), lineterminator="\n")
        w.writeheader()
        for r in out:
            w.writerow({k: (f"{v:.3e}" if isinstance(v, float) else v) for k, v in r.items()})


if __name__ == "__main__":
    main()
