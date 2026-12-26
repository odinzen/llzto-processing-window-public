"""Lithium budget and the manuscript's table values, from the equilibrium results in results/.

    python scripts/budget.py budget   # results/v13_runs.csv -> results/lithium_budget_v13.csv
    python scripts/budget.py report   # prints the values of Tables 3-5 and the numbers quoted in the text

results/v13_runs.csv holds one row per calculated case: temperature, atmosphere, LiOH(g) data set, the
lithium content of the gas, the main gas species and the condensed phases at equilibrium. Rows with
method "gas balance" are the dry nitrogen cases found from the hydrogen and oxygen balances (Section 2.3).

Stage 1 (excess present) has two bounds. "Li2O(s)" puts the excess at unit Li2O activity, the fastest it
can leave. "assemblage" follows what the database phases make of it, run at several excess amounts k
(mol Li2O per mol LLZTO) in 1 mol of gas, and the volume is the integral of dn/x over the excess.
Stage 2 (excess gone) gives the garnet decomposed per liter of gas at the Li-poor edge.
"""
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
VERSION = "v13"
RUNS = RES / f"{VERSION}_runs.csv"
BUDGET = RES / f"lithium_budget_{VERSION}.csv"
EXCESS_K = (0.01, 0.04, 0.1, 0.2, 0.325)

# IUPAC conventional atomic weights, g/mol
M = {"LI": 6.94, "LA": 138.905, "ZR": 91.224, "TA": 180.948, "O": 15.999, "H": 1.008}
LLZTO = {"LI": 6.5, "LA": 3.0, "ZR": 1.5, "TA": 0.5, "O": 12.0}
EXCESS_WT = 0.10  # patent: 10 wt% excess LiOH.H2O over the stoichiometric amount
P_REF_BAR = 1.01325
V_STP = 8.314462618 * 273.15 / 101325 * 1000  # L/mol, ideal gas at 0 degC and 1 atm
SQUIRES = "Squires 2020 (deficit 0.0025 at 1500 K)"
BOUND_NAMES = {"NASA": "NASA", "solid-gas LiOH": "solid-gas measurements"}

# Patent route, US 2023/0094026 A1, Example 1, paragraph [0052]
CALCINE_C, CALCINE_H = 950, 6.0
SINTER_C, SINTER_H = 1250, 0.5
PELLET_D_CM, PELLET_T_CM = 1.35, 0.10
LATTICE_A_CM = 12.93e-8  # c-LLZTO sintered in Pt, ACS AMI 12, 48580 (2020), Table 1
Z_GARNET = 8
AVOGADRO = 6.02214076e23


def molar_mass(comp):
    return sum(n * M[el] for el, n in comp.items())


M_LLZTO = molar_mass(LLZTO)
M_LIOH_H2O = M["LI"] + 2 * M["O"] + 3 * M["H"]
N_EXCESS = EXCESS_WT * LLZTO["LI"]  # mol Li per mol LLZTO, one Li per LiOH.H2O


# ---------------------------------------------------------------- import


def _phase_text(d):
    parts = []
    for s in d["solutions"]:
        if s["phase"] == "GARNET_LLZO":
            continue
        a = s["atoms_per_formula"]
        ta = f" (Ta {a['TA']:.3f})" if a.get("TA", 0) > 0 else ""
        parts.append(f"{s['phase']} {s['moles']:.4e}{ta}")
    parts += [f"{name} {mol:.4e}" for name, mol in d["pure"]]
    return "; ".join(parts)


def import_runs(pairs):
    rows = []
    for pair in pairs:
        name, path = pair.split("=", 1)
        for line in Path(path).read_text().splitlines():
            d = json.loads(line)
            row = {"run": name, "T_C": int(round(d["T_K"] - 273.15)), "atmosphere": d["atmosphere"],
                   "LiOH_data": BOUND_NAMES[d["bound"]]}
            if "error" in d or "li_atoms_in_gas_bar" not in d:
                rows.append({**row, "status": "no result"})
                continue
            p = d["p_bar"]
            row.update({
                "status": "ok", "Li_in_gas_bar": d["li_atoms_in_gas_bar"], "p_LiOH_bar": p["LIOH"],
                "p_LiOH_dimer_bar": p["LI2O2H2"], "p_Li2O_bar": p["LI2O"], "p_Li_bar": p["LI"],
                "p_H2O_bar": p["H2O"], "p_O2_bar": p["O2"],
            })
            if "solutions" in d:
                garnet = next(s for s in d["solutions"] if s["phase"] == "GARNET_LLZO")
                a = garnet["atoms_per_formula"]
                row.update({"charge": "1 mol solid of Li,La,Zr,Ta,O " + ",".join(f"{c:g}" for c in d["composition"])
                            + " in 100 mol gas", "garnet_mol": garnet["moles"], "garnet_Li_per_fu": a["LI"],
                            "garnet_Ta_per_fu": a["TA"], "other_phases": _phase_text(d)})
            else:
                row.update({"charge": "0.01 mol Li2O(s) in 1 mol gas",
                            "other_phases": "LI2O" if d["li2o_present"] else ""})
            rows.append(row)
    new = pd.DataFrame(rows)
    if RUNS.exists():
        old = pd.read_csv(RUNS)
        new = pd.concat([old[~old.run.isin(new.run.unique())], new], ignore_index=True)
    new["T_C"] = new.T_C.astype(int)
    new.to_csv(RUNS, index=False, float_format="%.6e")
    for (run, status), n in new.groupby(["run", "status"]).size().items():
        print(f"{run}: {n} {status}")


# ---------------------------------------------------------------- budget



# ---------------------------------------------------------------- budget


def _phases(text):
    out = {}
    for part in str(text).split(";"):
        mm = re.match(r"\s*(\S+)\s+([-+.\deE]+)(?:\s+\(Ta ([.\d]+)\))?", part)
        if mm:
            out[mm.group(1)] = (float(mm.group(2)), float(mm.group(3) or 0.0))
    return out


def decomposition(row):
    """Grams of LLZTO decomposed per mol of Li released at the edge, with the La, Zr, Ta and mass balances checked."""
    g, ta = row.garnet_mol, row.garnet_Ta_per_fu
    d = 7 - ta - row.garnet_Li_per_fu
    ph = _phases(row.other_phases)
    assert set(ph) <= {"LA2ZR2O7", "LA2O3"}, ph
    n_p, y = ph.get("LA2ZR2O7", (0.0, 0.0))
    n_l = ph.get("LA2O3", (0.0, 0.0))[0]
    for el, total in (("LA", 3 * g + n_p * (2 + y) + 2 * n_l), ("ZR", g * (2 - ta) + n_p * (2 - 2 * y)), ("TA", g * ta + n_p * y)):
        assert abs(total - LLZTO[el]) < 2e-3 * LLZTO[el], (el, total, row.T_C, row.atmosphere)
    remaining = {"LI": 7 - ta - d, "LA": 3.0, "ZR": 2 - ta, "TA": ta, "O": 12 - d / 2}
    d_li = LLZTO["LI"] - g * remaining["LI"]
    d_m = M_LLZTO - g * molar_mass(remaining)
    products = (n_p * molar_mass({"LA": 2 + y, "ZR": 2 - 2 * y, "TA": y, "O": 7}) + n_l * molar_mass({"LA": 2, "O": 3})
                + d_li / 2 * molar_mass({"LI": 2, "O": 1}))
    assert abs(products - d_m) < 5e-3 * d_m, (products, d_m)
    return d_m / d_li


def assemblage_volume(group):
    """V1 in L per g for the excess held as the calculated assemblage: integral of dn / x over n = 0..N_EXCESS."""
    g = group.sort_values("excess_k")
    n = 2 * g.excess_k.to_numpy()  # mol Li of excess per mol LLZTO
    x = g.Li_in_gas_bar.to_numpy() / P_REF_BAR
    # the smallest excess run stands for the last part of the excess (the assemblage is unchanged there)
    n = np.concatenate([[0.0], n])
    inv = np.concatenate([[1 / x[0]], 1 / x])
    if len(g) < len(EXCESS_K) or n[-1] < N_EXCESS - 1e-9:
        return np.nan  # a case is missing; the report lists it
    integral = np.trapezoid(inv, n)
    return integral * V_STP / M_LLZTO


def budget():
    runs = pd.read_csv(RUNS)
    ok = runs[runs.status == "ok"]
    key = ["T_C", "atmosphere", "LiOH_data"]
    edge = ok[ok.run == "edge_sq"].copy()
    edge["x2"] = edge.Li_in_gas_bar / P_REF_BAR
    edge["g_garnet_per_mol_Li"] = edge.apply(decomposition, axis=1)
    edge["decomposed_g_per_L"] = edge.x2 / V_STP * edge.g_garnet_per_mol_Li
    li2o = ok[ok.run == "li2o_unit"].copy()
    assert (li2o.other_phases == "LI2O").all()
    li2o["V1_Li2O_L_per_g"] = N_EXCESS / M_LLZTO / (li2o.Li_in_gas_bar / P_REF_BAR) * V_STP
    exc = ok[ok.run == "excess"]
    v_asm = (exc.groupby(key).apply(assemblage_volume, include_groups=False).rename("V1_assemblage_L_per_g").reset_index())
    full = exc[np.isclose(exc.excess_k, N_EXCESS / 2, atol=1e-3)][key + ["Li_in_gas_bar", "other_phases"]].rename(
        columns={"Li_in_gas_bar": "Li_in_gas_bar_full_excess", "other_phases": "phases_full_excess"})
    out = (edge[key + ["Li_in_gas_bar", "garnet_Ta_per_fu", "other_phases", "g_garnet_per_mol_Li", "decomposed_g_per_L"]]
           .merge(li2o[key + ["Li_in_gas_bar", "V1_Li2O_L_per_g"]].rename(columns={"Li_in_gas_bar": "Li_in_gas_bar_over_Li2O"}), on=key, how="outer")
           .merge(full, on=key, how="left").merge(v_asm, on=key, how="left"))
    out = out.sort_values(["atmosphere", "LiOH_data", "T_C"])
    out.to_csv(BUDGET, index=False, float_format="%.4e")
    print(f"{BUDGET.relative_to(ROOT)}: {len(out)} rows")
    return out


# ---------------------------------------------------------------- report

ATM = {"moist": "moist air, 2% H2O", "dry": "dry air, 10 ppm H2O", "dry_noN": "dry air, 10 ppm H2O, no Li-N gases",
       "n2": "N2, 1e-6 bar O2, 0.1% H2O", "dry_n2": "dry N2, 1e-6 bar O2, 5 ppm H2O"}
NASA, ALT = "NASA", "solid-gas measurements"
SHIFTS = {"garnet_minus": "G_cub -45 kJ", "garnet_upmax": "G_cub largest single-phase shift", "garnet_plus15": "G_cub +15 kJ", "garnet_plus30": "G_cub +30 kJ",
          "garnet_plus": "G_cub +45 kJ", "exchange_plus": "H_Ta +10 kJ", "exchange_minus": "H_Ta -10 kJ",
          "la2zr2o7_bolech": "La2Zr2O7 Bolech 1995"}


def _atm(name):
    return {v: k for k, v in ATM.items()}[name]


def _pivot(df, value="Li_in_gas_bar"):
    df = df.assign(atm=df.atmosphere.map(_atm))
    return df.pivot_table(index="T_C", columns=["atm", "LiOH_data"], values=value)


def _span(series):
    s = pd.Series(series).dropna()
    return f"{s.min():.3g}-{s.max():.3g}"


def report():
    runs = pd.read_csv(RUNS)
    bad = runs[runs.status != "ok"]
    if len(bad):
        print(f"cases without a result: {len(bad)}")
        print(bad.groupby(["run", "shift", "excess_k", "T_C", "atmosphere"], dropna=False).size().to_string())
    ok = runs[runs.status == "ok"]
    print("atmospheres:", sorted(ok.atmosphere.unique()))
    edge = ok[ok.run == "edge_sq"]
    e = _pivot(edge)

    print("\nTable 3, Li in the gas at the edge (bar), NASA (solid-gas)")
    for t, r in e.iterrows():
        print(f"  {t:5d}  " + "  ".join(f"{a}: {r[(a, NASA)]:.3g} ({r[(a, ALT)]:.3g})" for a in ATM if (a, NASA) in r))
    for lioh in (NASA, ALT):
        rat = e[("moist", lioh)] / e[("dry", lioh)]
        rat_n = e[("moist", lioh)] / e[("dry_noN", lioh)]
        print(f"moist/dry {lioh}: {rat.round(1).to_dict()}  moist/dry without Li-N gases: {rat_n.round(1).to_dict()}")
    for a in ATM:
        print(f"LiOH data factor {a}: {_span(e[(a, ALT)] / e[(a, NASA)])}")
    for a in ATM:
        print(f"Kuganathan/Squires check {a}:", end=" ")
        kug = ok[(ok.run == "edge_kug") & (ok.atmosphere.map(_atm) == a)]
        if len(kug):
            m = kug.merge(edge, on=["T_C", "atmosphere", "LiOH_data"], suffixes=("_k", ""))
            print(f"max |ratio-1| {(m.Li_in_gas_bar_k / m.Li_in_gas_bar - 1).abs().max():.1e} at {len(m)} cases")
        else:
            print("no runs")

    print("\nSpeciation, NASA")
    for a in ATM:
        sub = edge[(edge.atmosphere.map(_atm) == a) & (edge.LiOH_data == NASA)].sort_values("T_C")
        hyd = (sub.p_LIOH_bar + 2 * sub.p_LI2O2H2_bar) / sub.Li_in_gas_bar
        dim = 2 * sub.p_LI2O2H2_bar / sub.Li_in_gas_bar
        lin = (sub.p_LINO2_bar.fillna(0) + sub.p_LINO3_bar.fillna(0)) / sub.Li_in_gas_bar
        print(f"  {a:8s} hydroxides {dict(zip(sub.T_C, hyd.round(3)))}\n           dimer {dict(zip(sub.T_C, dim.round(3)))}"
              f"\n           LiNO2 {dict(zip(sub.T_C, (sub.p_LINO2_bar.fillna(0) / sub.Li_in_gas_bar).round(3)))}"
              f"\n           LiNO3 {dict(zip(sub.T_C, (sub.p_LINO3_bar.fillna(0) / sub.Li_in_gas_bar).round(3)))}")

    print("\nSection 3.3, where the Ta goes (edge)")
    ph = edge.other_phases.map(_phases)
    ta_p = ph.map(lambda d: d.get("LA2ZR2O7", (0, np.nan))[1])
    print(f"  phases at the edge: {sorted(set(edge.other_phases.str.replace(r'[-+.\deE()]+', '', regex=True).str.replace('Ta', '').str.split(';').explode().str.strip()))}")
    print(f"  Ta in La2Zr2O7 {ta_p.min():.3f}-{ta_p.max():.3f}")
    m1300 = edge[(edge.T_C == 1300) & (edge.atmosphere.map(_atm) == "moist")].set_index("LiOH_data")
    for lioh, r in m1300.iterrows():
        print(f"  1300 moist {lioh}: garnet decomposed {(1 - r.garnet_mol) * 100:.1f}%, garnet Ta {r.garnet_Ta_per_fu:.3f}")

    llzo = ok[ok.run == "llzo_sq"]
    if len(llzo):
        print("\nLLZTO / undoped LLZO, NASA")
        m = edge.merge(llzo, on=["T_C", "atmosphere", "LiOH_data"], suffixes=("", "_llzo"))
        m["ratio"] = m.Li_in_gas_bar / m.Li_in_gas_bar_llzo
        for a in ATM:
            sub = m[(m.atmosphere.map(_atm) == a) & (m.LiOH_data == NASA)]
            print(f"  {a:8s} {_span(sub.ratio)}   {dict(zip(sub.T_C, sub.ratio.round(3)))}")

    sens = ok[ok.run == "sens"]
    if len(sens):
        print("\nTable 4, ratio to the base edge value, all atmospheres and both LiOH data")
        m = sens.merge(edge, on=["T_C", "atmosphere", "LiOH_data"], suffixes=("", "_base"))
        m["ratio"] = m.Li_in_gas_bar / m.Li_in_gas_bar_base
        for sh, label in SHIFTS.items():
            sub = m[m["shift"] == sh]
            if len(sub):
                phases = sorted({p.split()[0] for t in sub.other_phases for p in str(t).split(";") if p.strip()})
                print(f"  {label:14s} n={len(sub):3d} ratio {_span(sub.ratio)}  phases {phases}  "
                      f"garnet decomposed {(1 - sub.garnet_mol.min()) * 100:.0f}% max")

    bud = pd.read_csv(BUDGET)
    bud["atm"] = bud.atmosphere.map(_atm)
    print("\nStage 1, gas over the excess relative to the edge")
    r_li2o = bud.Li_in_gas_bar_over_Li2O / bud.Li_in_gas_bar
    r_asm = bud.Li_in_gas_bar_full_excess / bud.Li_in_gas_bar
    print(f"  over Li2O(s) / edge {_span(r_li2o)}; full-excess assemblage / edge {_span(r_asm)}")
    print("\nTable 5, V1 (L/g) Li2O(s) | assemblage, and m2 (mg/L), NASA (solid-gas)")
    for t in (900, 950, 1000, 1100, 1200, 1250, 1300):
        for a in ATM:
            sub = bud[(bud.T_C == t) & (bud.atm == a)].set_index("LiOH_data")
            if NASA not in sub.index or ALT not in sub.index:
                continue
            n, s = sub.loc[NASA], sub.loc[ALT]
            print(f"  {t} {a:8s} V1 Li2O {n.V1_Li2O_L_per_g:.3g} ({s.V1_Li2O_L_per_g:.3g})  assemblage "
                  f"{n.V1_assemblage_L_per_g:.3g} ({s.V1_assemblage_L_per_g:.3g})  m2 {n.decomposed_g_per_L * 1e3:.3g} "
                  f"({s.decomposed_g_per_L * 1e3:.3g})  1% per {0.01 / n.decomposed_g_per_L:.3g} L/g  phases(full excess): {n.phases_full_excess}")
    print("  g LLZTO decomposed per mol Li at the edge", _span(bud.g_garnet_per_mol_Li))
    for a in ATM:
        sub = bud[bud.atm == a]
        for lioh in (NASA, ALT):
            v = sub[sub.LiOH_data == lioh].set_index("T_C")
            if {950, 1250} <= set(v.index):
                print(f"  {a:8s} {lioh:24s} V1(950)/V1(1250): Li2O {v.V1_Li2O_L_per_g[950] / v.V1_Li2O_L_per_g[1250]:.3g}, "
                      f"assemblage {v.V1_assemblage_L_per_g[950] / v.V1_assemblage_L_per_g[1250]:.3g}")
    w = bud[bud.T_C == 1250].set_index(["atm", "LiOH_data"])
    for lioh in (NASA, ALT):
        for col in ("V1_Li2O_L_per_g", "V1_assemblage_L_per_g"):
            print(f"  1250 {lioh} {col}: dry/moist {w.loc[('dry', lioh), col] / w.loc[('moist', lioh), col]:.3g}, "
                  f"dry N2/moist {w.loc[('dry_n2', lioh), col] / w.loc[('moist', lioh), col]:.3g}")
    # fraction of the garnet that the gas removing the excess would decompose at the edge, 1250 moist
    for lioh in (NASA, ALT):
        r = w.loc[("moist", lioh)]
        for col in ("V1_Li2O_L_per_g", "V1_assemblage_L_per_g"):
            print(f"  1250 moist {lioh} {col}: that gas would decompose {r[col] * r.decomposed_g_per_L * 100:.2g}% of the garnet")
    rho = Z_GARNET * M_LLZTO / (AVOGADRO * LATTICE_A_CM ** 3)
    pellet = rho * math.pi * (PELLET_D_CM / 2) ** 2 * PELLET_T_CM
    print(f"\nPatent pellet {pellet:.3f} g at {rho:.3f} g/cm3")
    for lioh in (NASA, ALT):
        r = w.loc[("moist", lioh)]
        print(f"  1250 moist {lioh}: excess per pellet Li2O {r.V1_Li2O_L_per_g * pellet:.3g} L, assemblage "
              f"{r.V1_assemblage_L_per_g * pellet:.3g} L; each further liter decomposes {r.decomposed_g_per_L / pellet * 100:.3g}% of it")
    li_loss = 0.5 / M_LLZTO * pellet
    r = bud[(bud.T_C == 1100) & (bud.atm == "moist") & (bud.LiOH_data == NASA)].iloc[0]
    print(f"  0.5 Li per fu from the pellet = {li_loss * 1e3:.3g} mmol; at 1100 moist edge needs {li_loss / (r.Li_in_gas_bar / P_REF_BAR) * V_STP:.3g} L")



if __name__ == "__main__":
    if sys.argv[1:2] == ["budget"]:
        budget()
    elif sys.argv[1:2] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
