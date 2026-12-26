"""Back-test claims reserving methods against what was actually paid.

Data: CAS Loss Reserving Database, Schedule P private passenger auto (ppauto).
Each company has a full 10x10 square for accident years 1988-1997, so we can
value the triangle at end-1997, estimate reserves, then compare with the
paid losses that actually emerged up to development year 10.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import reserving as rv

ROOT = Path(__file__).parent
DATA_URL = "https://www.casact.org/sites/default/files/2021-04/ppauto_pos.csv"
FIG = ROOT / "reports" / "figures"
METHODS = ["Chain ladder (paid)", "Chain ladder (incurred)", "Bornhuetter-Ferguson", "Cape Cod"]
COLORS = {"Chain ladder (paid)": "#2a6f97", "Chain ladder (incurred)": "#61a5c2",
          "Bornhuetter-Ferguson": "#e07a5f", "Cape Cod": "#81b29a"}

plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def load(path: Path | None) -> pd.DataFrame:
    if path is None:
        path = ROOT / "data" / "ppauto_pos.csv"
        if not path.exists():
            path.parent.mkdir(exist_ok=True)
            pd.read_csv(DATA_URL).to_csv(path, index=False)
    return pd.read_csv(path)


def clean_companies(d: pd.DataFrame) -> list[int]:
    """Keep companies with usable data: positive premium every year, non-negative
    and non-decreasing-on-average paid losses, and a meaningful book size."""
    keep = []
    for g, x in d.groupby("GRCODE"):
        prem = x.groupby("AccidentYear").EarnedPremNet_B.first()
        paid = x.pivot(index="AccidentYear", columns="DevelopmentLag", values="CumPaidLoss_B")
        inc = x.pivot(index="AccidentYear", columns="DevelopmentLag", values="IncurLoss_B")
        if (prem <= 0).any() or (paid.values < 0).any() or (paid.iloc[:, 0] <= 0).any():
            continue
        if (inc.iloc[:, 0] <= 0).any():
            continue
        if prem.sum() < 5_000:  # under ~$5m of premium over 10 years: too small/noisy
            continue
        keep.append(g)
    return keep


def squares(d: pd.DataFrame, codes) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    x = d[d.GRCODE.isin(codes)]
    paid = x.pivot_table(index="AccidentYear", columns="DevelopmentLag", values="CumPaidLoss_B", aggfunc="sum")
    inc = x.pivot_table(index="AccidentYear", columns="DevelopmentLag", values="IncurLoss_B", aggfunc="sum")
    prem = x.groupby(["GRCODE", "AccidentYear"]).EarnedPremNet_B.first().groupby("AccidentYear").sum()
    return paid, inc, prem


def estimate(paid_sq, inc_sq, prem) -> dict[str, pd.DataFrame]:
    tri_p, tri_i = rv.upper(paid_sq), rv.upper(inc_sq)
    cl = rv.chain_ladder(tri_p)
    # BF a-priori loss ratio: chain-ladder ultimate loss ratio of the 5 most mature years
    mature = cl.index[:5]
    elr = cl.loc[mature, "ultimate"].sum() / prem.loc[mature].sum()
    cl_inc = rv.chain_ladder(tri_i)
    paid_latest = rv.latest(tri_p)
    cl_inc = cl_inc.assign(latest=paid_latest, reserve=cl_inc.ultimate - paid_latest)  # reserve vs paid
    return {
        "Chain ladder (paid)": cl,
        "Chain ladder (incurred)": cl_inc,
        "Bornhuetter-Ferguson": rv.bornhuetter_ferguson(tri_p, prem, elr),
        "Cape Cod": rv.cape_cod(tri_p, prem),
    }


def actual_reserve(paid_sq) -> pd.Series:
    """Losses actually paid after the valuation date, up to development year 10."""
    return paid_sq.iloc[:, -1] - rv.latest(rv.upper(paid_sq))


def industry(d, codes) -> dict:
    paid_sq, inc_sq, prem = squares(d, codes)
    est = estimate(paid_sq, inc_sq, prem)
    act = actual_reserve(paid_sq)
    m = rv.mack(rv.upper(paid_sq))
    table = pd.DataFrame({k: v.reserve for k, v in est.items()})
    table["Actual"] = act
    table["Mack s.e. (CL paid)"] = m["se_by_year"]
    return {"paid": paid_sq, "inc": inc_sq, "prem": prem, "est": est, "table": table, "mack": m}


def per_company(d, codes) -> pd.DataFrame:
    rows = []
    for g in codes:
        paid_sq, inc_sq, prem = squares(d, [g])
        try:
            est = estimate(paid_sq, inc_sq, prem)
            m = rv.mack(rv.upper(paid_sq))
        except (ZeroDivisionError, ValueError, FloatingPointError):
            continue
        act = actual_reserve(paid_sq).sum()
        if act <= 0:
            continue
        row = {"GRCODE": g, "premium": prem.sum(), "actual": act, "mack_se": m["se_total"]}
        for k, v in est.items():
            row[k] = v.reserve.sum()
        rows.append(row)
    out = pd.DataFrame(rows)
    out = out[np.isfinite(out[METHODS]).all(axis=1) & np.isfinite(out.mack_se)]
    return out


def lognormal_interval(mean, se, level=0.95):
    cv2 = (se / mean) ** 2
    s = np.sqrt(np.log1p(cv2))
    mu = np.log(mean) - s**2 / 2
    z = stats.norm.ppf(0.5 + level / 2)
    return np.exp(mu - z * s), np.exp(mu + z * s)


# ----------------------------------------------------------------- figures
def fig_factors(ind):
    tri = rv.upper(ind["paid"])
    ata = pd.DataFrame(rv.age_to_age(tri), index=tri.index,
                       columns=[f"{j}-{j+1}" for j in range(1, tri.shape[1])])
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    im = ax.imshow(ata.values, cmap="Blues", aspect="auto", vmin=1, vmax=ata.values[np.isfinite(ata.values)].max())
    for (i, j), v in np.ndenumerate(ata.values):
        if np.isfinite(v):
            ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=7.5,
                    color="white" if v > 1.5 else "black")
    f = rv.chain_ladder_factors(tri)
    ax.set_xticks(range(ata.shape[1]), ata.columns)
    ax.set_yticks(range(ata.shape[0]), ata.index)
    ax.set_xlabel("Development period (years)")
    ax.set_ylabel("Accident year")
    ax.set_title("Paid age-to-age factors, industry triangle at 31 Dec 1997\n"
                 "Selected (volume-weighted): " + "  ".join(f"{x:.3f}" for x in f[:5]) + " ...", fontsize=10)
    ax.grid(False)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout()
    fig.savefig(FIG / "age_to_age_factors.png")
    plt.close(fig)


def fig_industry_by_year(ind):
    t = ind["table"]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(t))
    w = 0.17
    for k, m in enumerate(METHODS):
        ax.bar(x + (k - 1.5) * w, t[m] / 1e3, w, label=m, color=COLORS[m])
    ax.plot(x, t["Actual"] / 1e3, "ko-", label="Actual (paid to year 10)", lw=1.5)
    ax.set_xticks(x, t.index)
    ax.set_ylabel("Reserve ($ millions)")
    ax.set_title("Industry reserve at end-1997 by accident year: estimates vs what was actually paid")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(FIG / "industry_by_accident_year.png")
    plt.close(fig)


def fig_company_errors(comp):
    err = {m: (comp[m] / comp.actual - 1) * 100 for m in METHODS}
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    bp = ax.boxplot([err[m].clip(-100, 150) for m in METHODS], orientation="horizontal", widths=0.55,
                    patch_artist=True, showfliers=False, medianprops={"color": "black"})
    for patch, m in zip(bp["boxes"], METHODS):
        patch.set_facecolor(COLORS[m])
        patch.set_alpha(0.8)
    ax.axvline(0, color="grey", lw=1)
    ax.set_yticks(range(1, len(METHODS) + 1), METHODS)
    ax.set_xlabel("Reserve error vs actual (%)   (negative = under-reserved)")
    ax.set_title(f"Company-level reserve errors across {len(comp)} motor insurers (boxes: middle 50%)")
    fig.tight_layout()
    fig.savefig(FIG / "company_errors.png")
    plt.close(fig)


def fig_mack_z(comp):
    z = (comp.actual - comp["Chain ladder (paid)"]) / comp.mack_se
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.hist(z.clip(-8, 8), bins=np.arange(-8, 8.5, 0.5), color="#2a6f97", alpha=0.85, label="Companies")
    xs = np.linspace(-8, 8, 400)
    ax.plot(xs, stats.norm.pdf(xs) * len(z) * 0.5, "k--", label="If Mack's s.e. were right (N(0,1))")
    ax.axvspan(-1.96, 1.96, color="grey", alpha=0.12)
    ax.set_xlabel("(Actual - chain ladder estimate) / Mack standard error")
    ax.set_ylabel("Number of companies")
    ax.set_title("Mack's uncertainty is too narrow: actual outcomes land far outside it")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "mack_calibration.png")
    plt.close(fig)


def fig_drivers(ind):
    """Why the methods miss: payments sped up, loss ratios fell, case reserves moved."""
    p, i, prem = ind["paid"], ind["inc"], ind["prem"]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    axes[0].plot(p.index, p[1] / p.iloc[:, -1] * 100, "o-", color="#2a6f97")
    axes[0].set_title("Paid in year 1, % of final paid\n(payments sped up)", fontsize=9.5)
    axes[1].plot(p.index, p.iloc[:, -1] / prem * 100, "o-", color="#e07a5f")
    axes[1].set_title("Final loss ratio, %\n(BF's a-priori, from old years, goes stale)", fontsize=9.5)
    axes[2].plot(i.index, i[1] / p.iloc[:, -1] * 100, "o-", color="#61a5c2")
    axes[2].axhline(100, color="grey", lw=0.8)
    axes[2].set_title("Incurred at year 1, % of final paid\n(case reserves strengthened, then eased)", fontsize=9.5)
    for ax in axes:
        ax.set_xlabel("Accident year")
    fig.tight_layout()
    fig.savefig(FIG / "drivers.png")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=None)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)

    d = load(args.data)
    codes = clean_companies(d)
    print(f"companies: {d.GRCODE.nunique()} total, {len(codes)} after cleaning")

    ind = industry(d, codes)
    t = ind["table"]
    tot = t.sum()
    print("\nIndustry reserve at end-1997 ($000):")
    for m in METHODS + ["Actual"]:
        print(f"  {m:26s} {tot[m]:>12,.0f}   {(tot[m] / tot['Actual'] - 1) * 100:+6.1f}%")
    se = ind["mack"]["se_total"]
    print(f"  Mack s.e. (CL paid):       {se:>12,.0f}  (CV {se / tot['Chain ladder (paid)']:.1%})")

    comp = per_company(d, codes)
    summary = []
    for m in METHODS:
        e = comp[m] / comp.actual - 1
        summary.append({"method": m, "median_error_%": 100 * e.median(),
                        "median_abs_error_%": 100 * e.abs().median(),
                        "within_10%_share": (e.abs() <= 0.10).mean(),
                        "under_reserved_share": (e < 0).mean(),
                        "best_method_share": np.nan})
    s = pd.DataFrame(summary).set_index("method")
    abs_err = pd.DataFrame({m: (comp[m] / comp.actual - 1).abs() for m in METHODS})
    s["best_method_share"] = abs_err.idxmin(axis=1).value_counts(normalize=True).reindex(METHODS).fillna(0)

    lo, hi = lognormal_interval(comp["Chain ladder (paid)"], comp.mack_se)
    coverage = ((comp.actual >= lo) & (comp.actual <= hi)).mean()
    print(f"\nCompanies back-tested: {len(comp)}")
    print(s.round(3).to_string())
    print(f"Mack 95% interval coverage: {coverage:.1%}")

    out = ROOT / "reports"
    t.round(0).to_csv(out / "industry_reserves_by_year.csv")
    s.round(4).to_csv(out / "company_backtest_summary.csv")
    comp.round(1).to_csv(out / "company_backtest_detail.csv", index=False)
    pd.Series({"companies_total": d.GRCODE.nunique(), "companies_used": len(comp),
               "mack_95_coverage": round(coverage, 4)}).to_csv(out / "headline.csv", header=False)

    fig_factors(ind)
    fig_industry_by_year(ind)
    fig_company_errors(comp)
    fig_mack_z(comp)
    fig_drivers(ind)
    print("\nfigures written to", FIG)


if __name__ == "__main__":
    main()
