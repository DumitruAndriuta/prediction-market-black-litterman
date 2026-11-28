"""
backtest_v2.py - Polymarket-driven Black-Litterman backtest (revised).

What changed versus the first backtest
--------------------------------------
1. Multiple-testing control: the Granger screen across the 6 assets is
   Holm-corrected at each rebalance (ALPHA), instead of 12 uncorrected
   tests (6 assets x 2 lags) at p < 0.10.
2. The package is wired in: BL_pkg uses test_causality (forward AND reverse
   screen), build_view / estimate_magnitude (Eq. 4), build_pick_matrix,
   build_view_vector, omega_v1_probability_scaled (Eq. 5) and
   black_litterman_posterior. Its Polymarket series is dP = change in the
   probability of a cut at the next meeting, so psi has the units Eq. 4
   assumes (return per unit of probability).
3. Inference: stationary-bootstrap CI / p-value for the Sharpe difference vs
   equal weight, plus a placebo test (circularly shifted Polymarket series)
   that shows what the screen + optimiser produce when there is no real link.
4. A views-disabled control (BL_noviews) isolates what Polymarket adds.
5. Writes results_section.md with every number filled in from this run.

Strategies
----------
BL_orig          original spec: 12 raw Granger tests at p<0.10, VAR-forecast views
BL_holm          same views/Omega as BL_orig, but Holm-screened across assets
BL_pkg           package pipeline, Q = P*pi + q (Eq. 4 treated as an impact on the prior)
BL_pkg_literal   package pipeline, Q = q exactly as written in the paper
BL_noviews       BL prior only (equal-weight "market"), no Polymarket
EqualWeight, SPY benchmarks

Inputs (same files as before): fed_markets.csv, fed_daily.parquet
Run:  python backtest_v2.py                 (real data)
      python backtest_v2.py --synthetic     (smoke test, no files / network needed)
"""
import argparse
import warnings

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from statsmodels.stats.multitest import multipletests
from statsmodels.tsa.api import VAR
from statsmodels.tsa.stattools import grangercausalitytests

from black_litterman.bl_model import black_litterman_posterior
from black_litterman.causality import test_causality
from black_litterman.magnitude import build_pick_matrix, build_view, build_view_vector
from black_litterman.uncertainty import omega_v1_probability_scaled

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------- settings
ASSETS = ["SPY", "TLT", "SHY", "GLD", "UUP", "USO"]
START, END = "2024-03-15", "2026-10-08"
WINDOW = 200
REBAL = 5
H = 5
ALPHA = 0.10          # family-wise level for the Holm screen (also used as Omega scale)
TAU = 0.05
DELTA = 2.5
COST = 0.0010
SHIFT = 1             # 1 = conservative timing of the first backtest; 0 = VAR lag 1 only
N_BOOT = 5000
BLOCK = 10            # mean block length, stationary bootstrap
N_PLACEBO = 20
SEED = 7
TAG = ""
OUT = ["hold", "cut25", "cut50p", "hike"]
FAILS = {"granger_var": 0, "pkg": 0}     # counts of swallowed exceptions, printed at the end

ALL_STRATS = ["BL_orig", "BL_holm", "BL_pkg", "BL_pkg_literal",
              "BL_noviews", "EqualWeight", "SPY"]
PLACEBO_STRATS = ["BL_holm", "BL_pkg"]


# ------------------------------------------------------------- data building
def build_fed_index():
    """Fed expected-change index E (bps) and P(cut at next meeting), daily."""
    fm = pd.read_csv("fed_markets.csv", dtype={"id": str})
    fm["end_date"] = pd.to_datetime(fm["end_date"], utc=True).dt.tz_localize(None).dt.normalize()
    fm = fm.sort_values("volume", ascending=False).drop_duplicates(["meeting", "outcome"])

    d = pd.read_parquet("fed_daily.parquet")
    d["day"] = pd.to_datetime(d["day"])
    d = d.merge(fm[["id", "meeting", "outcome"]], left_on="market_id", right_on="id")

    mdate = fm.groupby("meeting")["end_date"].min()
    cal = pd.date_range(d["day"].min(), d["day"].max(), freq="D")

    pieces, coverage = {}, []
    for mt, md in mdate.items():
        sub = d[d["meeting"] == mt].pivot_table(
            index="day", columns="outcome", values="close", aggfunc="last")
        if "hold" not in sub.columns:
            continue
        present = list(sub.columns)
        sub = sub.reindex(cal).ffill().dropna(subset=present)
        for c in OUT:
            if c not in sub.columns:
                sub[c] = 0.0
        sub = sub[OUT]
        sub = sub[sub.index < md]
        if sub.empty:
            continue
        coverage.append(sub.sum(axis=1))          # probability mass before renormalising
        p = sub.div(sub.sum(axis=1), axis=0)
        E = -50 * p["cut50p"] - 25 * p["cut25"] + 25 * p["hike"]
        pcut = p["cut25"] + p["cut50p"]
        pieces[mt] = (E, pcut, md)

    rows = []
    for day in cal:
        cands = [(md, mt) for mt, (E, pc, md) in pieces.items() if md > day and day in E.index]
        if cands:
            md, mt = min(cands)
            rows.append((day, mt, pieces[mt][0][day], pieces[mt][1][day]))
    fx = pd.DataFrame(rows, columns=["day", "meeting", "E", "pcut"]).set_index("day")
    roll = fx["meeting"] != fx["meeting"].shift()
    fx["dX"] = fx["E"].diff()
    fx["dP"] = fx["pcut"].diff()
    fx.loc[roll, ["dX", "dP"]] = np.nan            # drop roll days
    fx.to_csv("fed_index_v2.csv")

    cov = pd.concat(coverage)
    print("fed index days:", len(fx), "| from", fx.index.min().date(), "to", fx.index.max().date())
    print("outcome probability mass before renormalising: median %.2f, 5th pct %.2f"
          % (cov.median(), cov.quantile(0.05)))
    return fx


def load_prices():
    import yfinance as yf
    px = yf.download(ASSETS, start=START, end=END, auto_adjust=True, progress=False)["Close"]
    px = px[ASSETS].dropna()
    px.index = pd.to_datetime(px.index).tz_localize(None)
    return px.pct_change().dropna()


def synthetic_data(seed=0):
    """Fake prices + fake Fed index with a weak planted dP -> SPY link."""
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-03-15", "2026-10-08")
    n = len(ASSETS)
    A = rng.normal(size=(n, n)) * 0.004
    cov = A @ A.T + np.eye(n) * 1e-4
    rets = pd.DataFrame(rng.multivariate_normal(np.full(n, 0.0002), cov, len(idx)),
                        index=idx, columns=ASSETS)
    cal = pd.date_range(idx[0], idx[-1], freq="D")
    meeting = np.repeat(np.arange(len(cal) // 45 + 1), 45)[:len(cal)]
    logit = np.cumsum(rng.normal(0, 0.15, len(cal)))
    pcut = 1 / (1 + np.exp(-(logit - np.maximum.accumulate(logit) * 0)))
    fx = pd.DataFrame({"meeting": meeting.astype(str), "pcut": pcut,
                       "E": -25 * pcut}, index=cal)
    roll = fx["meeting"] != fx["meeting"].shift()
    fx["dX"] = fx["E"].diff()
    fx["dP"] = fx["pcut"].diff()
    fx.loc[roll, ["dX", "dP"]] = np.nan
    plant = fx["dP"].fillna(0).reindex(idx, method="ffill").shift(1).fillna(0)
    rets["SPY"] = rets["SPY"] + 0.15 * plant
    return rets, fx


def build_signals(rets, fx):
    """Aligned dx, dp (changes) and pk (level of P(cut)), shifted by SHIFT."""
    cal = pd.date_range(fx.index.min(), fx.index.max(), freq="D")

    def cum_change(s):
        c = s.fillna(0).cumsum().reindex(cal).ffill()
        return c.reindex(rets.index, method="ffill").diff().shift(SHIFT)

    dx, dp = cum_change(fx["dX"]), cum_change(fx["dP"])
    pk = (fx["pcut"].reindex(cal).ffill().reindex(rets.index, method="ffill").shift(SHIFT))
    start = max(dx.first_valid_index(), dp.first_valid_index())
    rets = rets.loc[start:]
    return rets, dx.loc[start:].fillna(0.0), dp.loc[start:].fillna(0.0), pk.loc[start:].fillna(0.0)


def _granger(x):
    """grangercausalitytests dropped `verbose` in newer statsmodels; support both."""
    try:
        return grangercausalitytests(x, maxlag=2, verbose=False)
    except TypeError:
        return grangercausalitytests(x, maxlag=2)


# ---------------------------------------------------------------- BL engine
def optimise(mu, S):
    n = len(mu)
    f = lambda w: -(w @ mu - 0.5 * DELTA * w @ S @ w)
    cons = {"type": "eq", "fun": lambda w: w.sum() - 1}
    res = minimize(f, np.ones(n) / n, bounds=[(0, 1)] * n, constraints=cons, method="SLSQP")
    return res.x if res.success else np.ones(n) / n


def _bl_deviation(idx, devs, ps, S, pi):
    """Original update: views are deviations (Q - P pi), Omega scaled by p / ALPHA."""
    n = len(ASSETS)
    if not idx:
        return optimise(pi, S), 0
    Sh, pih = S * H / 252, pi * H / 252
    P = np.eye(n)[idx]
    Om = np.diag(TAU * np.diag(P @ Sh @ P.T) * np.maximum(ps, 0.01) / ALPHA)
    adj = TAU * Sh @ P.T @ np.linalg.solve(TAU * P @ Sh @ P.T + Om, np.array(devs))
    return optimise((pih + adj) * 252 / H, S), len(idx)


def _bl_package(rec, holm_ok, pk_now, S, pi, literal):
    """Package pipeline: Eq. 4 magnitudes, Eq. 5 Omega, master-formula posterior."""
    n = len(ASSETS)
    views = []
    for i, a in enumerate(ASSETS):
        res = rec[i].get("pkg")
        if res is None or not holm_ok[i]:
            continue
        v = build_view(a, {a: 1.0}, res, pk_now)       # enforces forward & not reverse
        if v is not None:
            views.append(v)
    if not views:
        return optimise(pi, S), 0
    Sh, pih = S * H / 252, pi * H / 252
    P = build_pick_matrix(views, ASSETS)
    q = build_view_vector(views)
    Q = q if literal else P @ pih + q
    Om = omega_v1_probability_scaled(Sh, P, TAU, np.full(len(views), pk_now))
    post = black_litterman_posterior(Sh, pih, P, Q, Om, TAU)
    return optimise(post.posterior_returns * 252 / H, S), len(views)


def compute_targets(rw, dxw, dpw, pk_now, strategies):
    n = len(ASSETS)
    S = rw.cov().values * 252 + 1e-8 * np.eye(n)
    pi = DELTA * S @ (np.ones(n) / n)
    out = {}
    if "EqualWeight" in strategies:
        out["EqualWeight"] = (np.ones(n) / n, None)
    if "SPY" in strategies:
        out["SPY"] = (np.eye(n)[ASSETS.index("SPY")], None)
    if "BL_noviews" in strategies:
        out["BL_noviews"] = (optimise(pi, S), 0)

    need_x = any(s in strategies for s in ("BL_orig", "BL_holm"))
    need_p = any(s in strategies for s in ("BL_pkg", "BL_pkg_literal"))
    rec = [dict() for _ in ASSETS]
    for i, a in enumerate(ASSETS):
        if need_x and dxw.std() > 0:
            try:
                g = _granger(np.column_stack([rw[a].values, dxw.values]))
                rec[i]["p_raw"] = min(g[1][0]["ssr_ftest"][1], g[2][0]["ssr_ftest"][1])
                data = pd.DataFrame({"dx": dxw.values, "r": rw[a].values})
                res = VAR(data).fit(2)
                fc = res.forecast(data.values[-2:], steps=H)
                rec[i]["dev"] = fc[:, 1].sum() - H * res.mean()[1]
                rec[i]["p_f"] = float(res.test_causality("r", "dx", kind="f").pvalue)
            except Exception:
                FAILS["granger_var"] += 1
        if need_p and dpw.std() > 0:
            try:
                rec[i]["pkg"] = test_causality(rw[a], dpw, lag_order=2, alpha=ALPHA)
            except Exception:
                FAILS["pkg"] += 1

    if "BL_orig" in strategies:
        idx = [i for i in range(n) if rec[i].get("p_raw", 1) < ALPHA and "dev" in rec[i]]
        out["BL_orig"] = _bl_deviation(idx, [rec[i]["dev"] for i in idx],
                                       [rec[i]["p_raw"] for i in idx], S, pi)
    if "BL_holm" in strategies:
        ok = [i for i in range(n) if "p_f" in rec[i]]
        idx, devs, adjs = [], [], []
        if ok:
            rej, adj, _, _ = multipletests([rec[i]["p_f"] for i in ok], alpha=ALPHA, method="holm")
            for k, i in enumerate(ok):
                if rej[k]:
                    idx.append(i); devs.append(rec[i]["dev"]); adjs.append(adj[k])
        out["BL_holm"] = _bl_deviation(idx, devs, adjs, S, pi)
    if need_p:
        ok = [i for i in range(n) if "pkg" in rec[i]]
        holm_ok = [False] * n
        if ok:
            rej, _, _, _ = multipletests([rec[i]["pkg"].forward_p_value for i in ok],
                                         alpha=ALPHA, method="holm")
            for k, i in enumerate(ok):
                holm_ok[i] = bool(rej[k])
        for name, lit in (("BL_pkg", False), ("BL_pkg_literal", True)):
            if name in strategies:
                out[name] = _bl_package(rec, holm_ok, pk_now, S, pi, lit)
    return out


# ---------------------------------------------------------------- backtester
def run_backtest(rets, dx, dp, pk, strategies):
    n = len(ASSETS)
    dates = rets.index
    rebal = set(range(WINDOW, len(dates), REBAL))
    port = {k: [] for k in strategies}
    w = {k: np.zeros(n) for k in strategies}
    turn = {k: [] for k in strategies}
    nviews = {k: [] for k in strategies}
    for j in range(len(dates)):
        r = rets.iloc[j].values
        tg = None
        if j in rebal:
            sl = slice(j - WINDOW + 1, j + 1)
            tg = compute_targets(rets.iloc[sl], dx.iloc[sl], dp.iloc[sl], pk.iloc[j], strategies)
        for k in strategies:
            pr = w[k] @ r
            if w[k].sum() > 0:
                w[k] = w[k] * (1 + r) / (1 + pr)
            if tg is not None:
                tgt, nv = tg[k]
                if nv is not None:
                    nviews[k].append(nv)
                t = np.abs(tgt - w[k]).sum()
                turn[k].append(t)
                pr -= COST * t
                w[k] = tgt
            if j >= WINDOW:
                port[k].append((dates[j], pr))
    res = pd.DataFrame({k: pd.Series(dict(v)) for k, v in port.items()})
    return res, turn, nviews


def sharpe(x):
    x = np.asarray(x)
    return x.mean(-1) / x.std(-1, ddof=1) * np.sqrt(252)


def stats_table(res, turn):
    def one(x):
        eq = (1 + x).cumprod()
        yrs = len(x) / 252
        return pd.Series({"ann return": eq.iloc[-1] ** (1 / yrs) - 1,
                          "ann vol": x.std() * np.sqrt(252),
                          "sharpe": sharpe(x.values),
                          "max drawdown": (eq / eq.cummax() - 1).min()})
    t = res.apply(one).T
    t["avg turnover"] = [np.mean(turn[k]) for k in res.columns]
    return t


def stationary_bootstrap_idx(T, B, L, rng):
    idx = np.empty((B, T), dtype=int)
    idx[:, 0] = rng.integers(0, T, B)
    new = rng.random((B, T)) < 1.0 / L
    starts = rng.integers(0, T, (B, T))
    for t in range(1, T):
        idx[:, t] = np.where(new[:, t], starts[:, t], (idx[:, t - 1] + 1) % T)
    return idx


def sharpe_diff_bootstrap(a, b, rng):
    """Paired stationary bootstrap of Sharpe(a) - Sharpe(b)."""
    a, b = np.asarray(a), np.asarray(b)
    d_obs = sharpe(a) - sharpe(b)
    idx = stationary_bootstrap_idx(len(a), N_BOOT, BLOCK, rng)
    boot = sharpe(a[idx]) - sharpe(b[idx])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = float(np.mean(np.abs(boot - d_obs) >= abs(d_obs)))   # centred two-sided
    return d_obs, lo, hi, p


def placebo_test(rets, dx, dp, pk, rng):
    T = len(rets)
    rows = []
    for m in range(N_PLACEBO):
        s = int(rng.integers(30, T - 30))
        sh = lambda x: pd.Series(np.roll(x.values, s), index=x.index)
        res, _, nv = run_backtest(rets, sh(dx), sh(dp), sh(pk), PLACEBO_STRATS)
        rows.append({**{f"sharpe_{k}": sharpe(res[k].values) for k in PLACEBO_STRATS},
                     **{f"views_{k}": np.mean(nv[k]) for k in PLACEBO_STRATS}})
        print(f"  placebo {m + 1}/{N_PLACEBO}", end="\r")
    print()
    return pd.DataFrame(rows)


# -------------------------------------------------------------------- report
def write_results_section(table, boots, nviews, plc, d0, d1, ndays):
    L = []
    L.append("## Results\n")
    L.append(f"The backtest covers {d0} to {d1} ({ndays} trading days after the {WINDOW}-day "
             f"estimation window), rebalancing every {REBAL} trading days with a "
             f"{COST * 1e4:.0f} bps cost per unit of turnover. All strategies are long-only and "
             f"fully invested across {', '.join(ASSETS)}.\n")
    L.append("| Strategy | Ann. return | Ann. vol | Sharpe | Max drawdown | Avg turnover |")
    L.append("|---|---|---|---|---|---|")
    for k, r in table.iterrows():
        L.append(f"| {k} | {r['ann return']:.1%} | {r['ann vol']:.1%} | {r['sharpe']:.2f} | "
                 f"{r['max drawdown']:.1%} | {r['avg turnover']:.2f} |")
    L.append("")
    L.append("**View activity.** " + "; ".join(
        f"{k}: {np.mean(v):.2f} views per rebalance, none in {np.mean(np.array(v) == 0):.0%} of rebalances"
        for k, v in nviews.items() if k.startswith("BL_") and k != "BL_noviews") + ".\n")
    L.append("**Inference.** Paired stationary-bootstrap "
             f"({N_BOOT} resamples, mean block {BLOCK} days) Sharpe differences:\n")
    L.append("| Comparison | Sharpe diff | 95% CI | p-value |")
    L.append("|---|---|---|---|")
    for name, (d, lo, hi, p) in boots.items():
        L.append(f"| {name} | {d:+.2f} | [{lo:+.2f}, {hi:+.2f}] | {p:.2f} |")
    L.append("")
    sig = [n for n, v in boots.items() if v[3] < 0.05]
    if sig:
        L.append("Differences significant at 5%: " + ", ".join(sig) + ". Treat with caution given "
                 "the short sample and the number of comparisons.\n")
    else:
        L.append("No Sharpe difference is significant at the 5% level, so the sample does not "
                 "support a claim that Polymarket-derived views improve risk-adjusted returns.\n")
    if plc is not None and len(plc):
        L.append(f"**Placebo test.** Re-running the strategies {len(plc)} times with the "
                 "Polymarket series circularly shifted by a random offset (which keeps its "
                 "autocorrelation but breaks its link to returns):\n")
        L.append("| Strategy | Real Sharpe | Placebo median | Placebo 5th-95th pct | Real-Sharpe percentile | "
                 "Placebo views / rebalance | Real views / rebalance |")
        L.append("|---|---|---|---|---|---|---|")
        for k in PLACEBO_STRATS:
            s = plc[f"sharpe_{k}"]
            real = table.loc[k, "sharpe"]
            L.append(f"| {k} | {real:.2f} | {s.median():.2f} | {s.quantile(.05):.2f} to "
                     f"{s.quantile(.95):.2f} | {np.mean(s < real):.0%} | "
                     f"{plc[f'views_{k}'].mean():.2f} | {np.mean(nviews[k]):.2f} |")
        L.append("\nIf the real Sharpe sits inside the placebo range, or real view counts are "
                 "similar to placebo view counts, the screen is selecting noise rather than "
                 "signal.\n")
    open(f"results_section{TAG}.md", "w").write("\n".join(L))


# ---------------------------------------------------------------------- main
def main():
    global SHIFT, N_PLACEBO, ALPHA, N_BOOT, TAG
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--shift", type=int, default=SHIFT)
    ap.add_argument("--alpha", type=float, default=ALPHA)
    ap.add_argument("--placebos", type=int, default=N_PLACEBO)
    ap.add_argument("--boot", type=int, default=N_BOOT)
    ap.add_argument("--fx", default=None)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    import os
    base = ("synthetic" if a.synthetic else
            os.path.splitext(os.path.basename(a.fx))[0].replace("event_", "")
            if a.fx else "fed")
    TAG = f"_{base}_s{a.shift}_p{a.placebos}{a.tag}"
    SHIFT, ALPHA, N_PLACEBO, N_BOOT = a.shift, a.alpha, a.placebos, a.boot
    rng = np.random.default_rng(SEED)

    if a.synthetic:
        rets, fx = synthetic_data()
    else:
        fx = (pd.read_csv(a.fx, index_col=0, parse_dates=True)
              if a.fx else build_fed_index())
        rets = load_prices()
    rets, dx, dp, pk = build_signals(rets, fx)
    if a.fx:
        end = fx.index.max()
        rets, dx, dp, pk = (rets.loc[:end], dx.loc[:end],
                            dp.loc[:end], pk.loc[:end])
    print("backtest data:", rets.index.min().date(), "to", rets.index.max().date(), "|", len(rets), "days")
    print("corr(dP, next-day return):")
    print(rets.apply(lambda c: c.corr(dp.shift(1))).round(3).to_string())

    res, turn, nviews = run_backtest(rets, dx, dp, pk, ALL_STRATS)
    print("swallowed exceptions (asset-rebalance fits that failed):", FAILS)
    res.to_csv(f"backtest_v2{TAG}_returns.csv")
    table = stats_table(res, turn)
    print("\nResults", res.index.min().date(), "to", res.index.max().date())
    print(table.round(3).to_string())
    for k, v in nviews.items():
        if k.startswith("BL_") and k != "BL_noviews":
            print(f"{k}: views/rebalance {np.mean(v):.2f} | no-view share {np.mean(np.array(v) == 0):.2f}")

    boots = {}
    for k in ("BL_orig", "BL_holm", "BL_pkg", "BL_pkg_literal"):
        boots[f"{k} vs EqualWeight"] = sharpe_diff_bootstrap(res[k], res["EqualWeight"], rng)
    for k in ("BL_holm", "BL_pkg"):
        boots[f"{k} vs BL_noviews"] = sharpe_diff_bootstrap(res[k], res["BL_noviews"], rng)
    print("\nSharpe differences (paired stationary bootstrap):")
    for n, (d, lo, hi, p) in boots.items():
        print(f"  {n:28s} {d:+.2f}  95% CI [{lo:+.2f}, {hi:+.2f}]  p={p:.2f}")

    plc = None
    if N_PLACEBO > 0:
        print(f"\nPlacebo test ({N_PLACEBO} shifted runs)")
        plc = placebo_test(rets, dx, dp, pk, rng)
        plc.to_csv(f"placebo_v2{TAG}.csv", index=False)
        print(plc.describe().loc[["mean", "50%"]].round(3).to_string())

    write_results_section(table, boots, nviews, plc,
                          res.index.min().date(), res.index.max().date(), len(res))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    (1 + res).cumprod().plot(figsize=(10, 5), title="Growth of 1")
    plt.tight_layout()
    plt.savefig(f"backtest_v2{TAG}.png", dpi=150)
    print(f"saved backtest_v2{TAG}.png, backtest_v2{TAG}_returns.csv, "
          f"results_section{TAG}.md")


if __name__ == "__main__":
    main()
