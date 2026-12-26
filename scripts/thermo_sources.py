"""Readers for the two open thermochemical sets: NASA Glenn 9-coefficient polynomials and NIST-JANAF.

Both return G(T) in J/mol on the common enthalpy reference (elements in their stable state at
298.15 K, H = dfH298 there) with third-law entropies, so reaction Gibbs energies can be summed
directly. Standard state is 1 bar for both.
"""
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

R = 8.314462618
# The NASA coefficients are dimensionless; they were fitted with R = 8.314510 (CODATA 1986), the
# value that reproduces each header dfH298 from b1 exactly, so it is the one used to rescale them.
R_NASA = 8.314510


def _fnum(s):
    s = s.strip().replace("D", "E")
    return float(s) if s else 0.0


class Nasa9:
    def __init__(self, path: Path):
        self.lines = Path(path).read_text(encoding="latin-1").splitlines()

    def segments(self, name):
        """Return (dfH298, [(Tlo, Thi, a[7], b[2]), ...]) for one species."""
        lines = self.lines
        i = next(k for k, line in enumerate(lines) if line.split()[:1] == [name])
        nint = int(lines[i + 1][:2])
        hf = _fnum(lines[i + 1][65:80])
        segs, k = [], i + 2
        for _ in range(nint):
            tlo, thi = _fnum(lines[k][:11]), _fnum(lines[k][11:22])
            a = [_fnum(lines[k + 1][j * 16:(j + 1) * 16]) for j in range(5)]
            a += [_fnum(lines[k + 2][j * 16:(j + 1) * 16]) for j in range(2)]
            b = [_fnum(lines[k + 2][48:64]), _fnum(lines[k + 2][64:80])]
            segs.append((tlo, thi, a, b))
            k += 3
        return hf, segs

    def props(self, name, T):
        """Cp (J/mol K), H (J/mol, includes dfH298) and S (J/mol K) at T."""
        _, segs = self.segments(name)
        # A species tabulated from 300 K is evaluated at 298.15 K on its first range.
        seg = segs[0]
        for s in segs:
            if s[0] - 1e-6 <= T <= s[1] + 1e-6:
                seg = s
                break
        else:
            if T > segs[-1][1]:
                raise ValueError(f"{name}: {T} K is above the NASA range ({segs[-1][1]} K)")
        _, _, a, b = seg
        cp = a[0] / T**2 + a[1] / T + a[2] + a[3] * T + a[4] * T**2 + a[5] * T**3 + a[6] * T**4
        h = (-a[0] / T**2 + a[1] * math.log(T) / T + a[2] + a[3] * T / 2 + a[4] * T**2 / 3
             + a[5] * T**3 / 4 + a[6] * T**4 / 5 + b[0] / T)
        s = (-a[0] / (2 * T**2) - a[1] / T + a[2] * math.log(T) + a[3] * T + a[4] * T**2 / 2
             + a[5] * T**3 / 3 + a[6] * T**4 / 4 + b[1])
        return cp * R_NASA, h * R_NASA * T, s * R_NASA

    def G(self, name, T):
        _, h, s = self.props(name, T)
        return h - T * s


class Janaf:
    """One JANAF .txt table. Columns: T, Cp, S, -[G-H(Tr)]/T, H-H(Tr), dfH, dfG, log Kf."""

    def __init__(self, path: Path):
        rows = []
        for line in Path(path).read_text(encoding="latin-1").splitlines()[2:]:
            p = line.split("\t")
            try:
                rows.append([float(p[0])] + [float(x) if x not in ("", "INFINITE") else math.nan
                                             for x in p[1:8]])
            except (ValueError, IndexError):
                continue
        self.table = {r[0]: r[1:] for r in rows}
        t = np.array([r[0] for r in rows if r[0] >= 298.15])
        dfh298 = self.table[298.15][4]
        g = np.array([1000 * (dfh298 + self.table[x][3]) - x * self.table[x][1] for x in t])
        self._g = CubicSpline(t, g)
        self.tmax = t.max()

    def row(self, T):
        return self.table[T]

    def G(self, T):
        if not 298.15 <= T <= self.tmax:
            raise ValueError(f"{T} K is outside the JANAF table")
        return float(self._g(T))
