# llzto-processing-window-public

Code and data for the paper "A CALPHAD description of Ta-doped Li<sub>7</sub>La<sub>3</sub>Zr<sub>2</sub>O<sub>12</sub> predicts that water in the furnace atmosphere sets its lithium loss during sintering" by Michael E. Bustamante and Gabriel Bustamante (Odinzen LLC). The paper calculates the equilibrium lithium content of the gas over Li<sub>6.5</sub>La<sub>3</sub>Zr<sub>1.5</sub>Ta<sub>0.5</sub>O<sub>12</sub> at 900–1300 °C in moist air, dry air and nitrogen, then converts it into a lithium budget for sintering. This repository holds the calculated results, the measured literature data and the scripts that turn them into every figure and table value in the paper.

The thermodynamic database files are not included. They are available from the corresponding author upon reasonable request.

## Contents

| Folder | What is in it |
|---|---|
| `results/` | The calculated equilibria (`v13_runs.csv`, one row per case), the lithium budget, the gas balance check, the sensitivity and stability margins, the held-out Li<sub>2</sub>O activities, the heat capacity model and the vapor pressure residuals |
| `results/mlip/` | Energies from the MACE MP-0, MP-0b3 and MPA-0 models used for the Ta exchange energy, the Ta phases and the garnet phonons |
| `data/` | Measured values taken from the literature, each row with its DOI and the table and page it came from |
| `data/structures/` | Crystal structures from the Materials Project used as starting cells for the MACE calculations |
| `scripts/` | The figure, table and budget scripts, and the check of the gas data against measured vapor pressures |
| `figures/` | The figures as they appear in the paper |

## Setup and running

```
conda env create -f environment.yml
conda activate llzto-processing-window-public
python scripts/budget.py budget        # results/v13_runs.csv -> results/lithium_budget_v13.csv
python scripts/budget.py report        # the values of Tables 3-5 and the numbers quoted in the text
python scripts/make_figures.py         # Figures 1-4 into figures/
python scripts/graphical_abstract.py   # the graphical abstract
```

Each command takes a few seconds. The figures come out identical to those in `figures/`.

| Figure | File |
|---|---|
| 1 | `fig_lithium_in_gas` |
| 2 | `fig_heldout_li_ta` |
| 3 | `fig_garnet_cp` |
| 4 | `fig_lithium_budget` |

The gas data check (Table 2) needs the NASA Glenn thermodynamic data file `thermo.inp`, from the NASA CEA distribution, saved as `NASA_CEA_thermo.inp`, and the NIST-JANAF tables for the species listed in `scripts/vaporization_check.py`, saved as `JANAF_<code>.txt` (for example `JANAF_Li-014.txt`). With these in one folder,

```
python scripts/vaporization_check.py <that folder>
```

writes `results/vaporization_residuals.csv` and `results/vaporization_summary.csv`.

## Citation and license

Cite the paper. `CITATION.cff` gives the repository itself.

Code is MIT (see LICENSE). Data and figures are CC BY 4.0. The structures in `data/structures/` are from the Materials Project (A. Jain et al., APL Materials 1, 011002 (2013)), distributed under CC BY 4.0. The MACE models are MIT licensed.
