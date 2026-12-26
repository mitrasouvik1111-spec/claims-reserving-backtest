"""Loss reserving methods on a cumulative claims triangle.

A triangle is a square DataFrame (accident years x development lags) where only
the upper-left part is known: cell (i, j) is known when i + j <= n - 1
(0-based). Unknown cells are NaN.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def upper(square: pd.DataFrame) -> pd.DataFrame:
    """Blank out the cells that would not yet be known at the valuation date."""
    n = square.shape[0]
    mask = np.add.outer(np.arange(n), np.arange(square.shape[1])) <= n - 1
    return square.where(mask)


def latest(tri: pd.DataFrame) -> pd.Series:
    """Latest known (diagonal) value for each accident year."""
    return tri.apply(lambda r: r.dropna().iloc[-1], axis=1)


def age_to_age(tri: pd.DataFrame) -> pd.DataFrame:
    """Individual development factors C(i, j+1) / C(i, j)."""
    return tri.iloc[:, 1:].values / tri.iloc[:, :-1].values


def chain_ladder_factors(tri: pd.DataFrame) -> np.ndarray:
    """Volume-weighted development factors f_j = sum C(i,j+1) / sum C(i,j)."""
    n_dev = tri.shape[1]
    f = np.ones(n_dev - 1)
    for j in range(n_dev - 1):
        both = tri.iloc[:, j + 1].notna()
        num = tri.loc[both].iloc[:, j + 1].sum()
        den = tri.loc[both].iloc[:, j].sum()
        f[j] = num / den if den > 0 else 1.0
    return f


def cdf_to_ultimate(tri: pd.DataFrame, f: np.ndarray) -> pd.Series:
    """Cumulative development factor from each accident year's latest age to ultimate."""
    cum = np.append(np.cumprod(f[::-1])[::-1], 1.0)  # cum[j] = prod f_j..f_{J-1}
    ages = tri.notna().sum(axis=1) - 1
    return pd.Series(cum[ages.values], index=tri.index)


def chain_ladder(tri: pd.DataFrame) -> pd.DataFrame:
    f = chain_ladder_factors(tri)
    paid = latest(tri)
    cdf = cdf_to_ultimate(tri, f)
    ult = paid * cdf
    return pd.DataFrame({"latest": paid, "cdf": cdf, "ultimate": ult, "reserve": ult - paid})


def bornhuetter_ferguson(tri: pd.DataFrame, premium: pd.Series, elr: float) -> pd.DataFrame:
    """BF: reserve = a-priori ultimate x share of losses still to emerge."""
    f = chain_ladder_factors(tri)
    paid = latest(tri)
    cdf = cdf_to_ultimate(tri, f)
    reserve = elr * premium * (1 - 1 / cdf)
    return pd.DataFrame({"latest": paid, "cdf": cdf, "ultimate": paid + reserve, "reserve": reserve})


def cape_cod(tri: pd.DataFrame, premium: pd.Series) -> pd.DataFrame:
    """Cape Cod (Stanard-Buhlmann): the a-priori loss ratio is estimated from the triangle itself."""
    f = chain_ladder_factors(tri)
    paid = latest(tri)
    cdf = cdf_to_ultimate(tri, f)
    used_premium = premium / cdf
    elr = paid.sum() / used_premium.sum()
    reserve = elr * premium * (1 - 1 / cdf)
    out = pd.DataFrame({"latest": paid, "cdf": cdf, "ultimate": paid + reserve, "reserve": reserve})
    out.attrs["elr"] = elr
    return out


def mack(tri: pd.DataFrame) -> dict:
    """Mack (1993) standard error of the chain-ladder reserve, by accident year and in total."""
    C = tri.values.astype(float)
    n, J = C.shape
    f = chain_ladder_factors(tri)

    # sigma^2_j: variance parameter of each development step
    sig2 = np.full(J - 1, np.nan)
    for j in range(J - 1):
        rows = ~np.isnan(C[:, j + 1])
        k = rows.sum()
        if k > 1:
            ind = C[rows, j + 1] / C[rows, j]
            sig2[j] = (C[rows, j] * (ind - f[j]) ** 2).sum() / (k - 1)
    # last step has a single observation: Mack's extrapolation
    if np.isnan(sig2[-1]):
        a, b = sig2[-3], sig2[-2]
        sig2[-1] = min(b**2 / a if a > 0 else 0.0, min(a, b))

    # complete the square with chain-ladder projections
    full = C.copy()
    for i in range(n):
        for j in range(J - 1):
            if np.isnan(full[i, j + 1]):
                full[i, j + 1] = full[i, j] * f[j]

    col_sums = np.array([np.nansum(C[: n - 1 - j, j]) for j in range(J)])  # sum over rows known at j+1
    mse = np.zeros(n)
    for i in range(n):
        age = n - 1 - i
        s = 0.0
        for k in range(age, J - 1):
            s += sig2[k] / f[k] ** 2 * (1 / full[i, k] + 1 / col_sums[k])
        mse[i] = full[i, -1] ** 2 * s

    # total: add covariance terms between accident years (shared factor estimation error)
    total = mse.sum()
    for i in range(n):
        for l in range(i + 1, n):
            age = n - 1 - i
            s = sum(2 * sig2[k] / f[k] ** 2 / col_sums[k] for k in range(age, J - 1))
            total += full[i, -1] * full[l, -1] * s
    return {"se_by_year": pd.Series(np.sqrt(mse), index=tri.index), "se_total": float(np.sqrt(total)), "sigma2": sig2}
