import os
import sys
import time

import duckdb
import numpy as np
import pandas as pd
from huggingface_hub import get_token

HF_PATH = "hf://datasets/SII-WANGZJ/Polymarket_data/quant.parquet"
MIN_VOLUME = 500_000     # market volume filter in USD
MIN_DAYS = 30            # minimum market lifetime
MAX_MARKETS = 60         # per family, highest volume first
EXT = 0.02               # ignore prices within 2% of 0 or 1 (resolution jumps)
STALE = 5                # max days since the last trade to count a price

FAMILIES = {
    "tariffs": r"tariff|trade war|trade deal",
    "shutdown": r"shutdown",
    "recession": r"recession",
    "inflation": r"inflation|\bcpi\b",
    "oil": r"\b(?:oil|crude|wti|brent)\b",
    "crypto": r"bitcoin|\bbtc\b|ethereum|crypto",
}

# 1. Pick the markets
m = pd.read_parquet("markets.parquet")
m["created_at"] = pd.to_datetime(m["created_at"], utc=True)
m["end_date"] = pd.to_datetime(m["end_date"], utc=True)
m["days"] = (m["end_date"] - m["created_at"]).dt.days
m["id"] = m["id"].astype(str)
text = (m["question"].fillna("") + " " + m["event_title"].fillna("")).str.lower()

parts = []
for fam, pat in FAMILIES.items():
    f = m[text.str.contains(pat, regex=True)
          & (m["volume"] >= MIN_VOLUME) & (m["days"] >= MIN_DAYS)]
    f = f.sort_values("volume", ascending=False).head(MAX_MARKETS).copy()
    f["family"] = fam
    parts.append(f)
sel = pd.concat(parts)
sel[["id", "family", "question", "volume", "created_at", "end_date"]].to_csv(
    "event_markets.csv", index=False)

for fam in FAMILIES:
    f = sel[sel["family"] == fam]
    print(f"\n{fam}: {len(f)} markets")
    for q in f["question"].head(5):
        print("   ", q[:90])

# 2. Pull daily prices from Hugging Face (skipped if already saved)
if os.path.exists("event_daily.parquet") and "--refresh" not in sys.argv:
    daily = pd.read_parquet("event_daily.parquet")
    print("\nusing saved event_daily.parquet")
else:
    token = get_token()
    if not token:
        raise SystemExit("No Hugging Face token found. Run: hf auth login")
    con = duckdb.connect()
    con.execute("SET http_retries = 8")
    con.execute("SET http_retry_wait_ms = 2000")
    con.execute("SET http_retry_backoff = 2")
    con.execute(f"CREATE SECRET hf (TYPE HUGGINGFACE, TOKEN '{token}')")
    ids = sel[["id"]].drop_duplicates()
    con.register("ids", ids)
    ts = """CASE WHEN timestamp > 100000000000
              THEN to_timestamp(timestamp / 1000)
              ELSE to_timestamp(timestamp) END"""
    query = f"""
        SELECT CAST(market_id AS VARCHAR) AS market_id,
               CAST({ts} AS DATE) AS day,
               arg_max(price, timestamp) AS close,
               sum(usd_amount) AS usd,
               count(*) AS n
        FROM read_parquet('{HF_PATH}')
        WHERE CAST(market_id AS VARCHAR) IN (SELECT id FROM ids)
        GROUP BY 1, 2
        ORDER BY 1, 2
    """
    daily = None
    for attempt in range(1, 4):
        try:
            t0 = time.time()
            daily = con.execute(query).df()
            print("\nquery time:", round(time.time() - t0), "seconds")
            break
        except Exception as e:
            print(f"attempt {attempt} failed: {str(e)[:200]}")
            if attempt < 3:
                time.sleep(70)
    if daily is None:
        raise SystemExit("All attempts failed.")
    daily.to_parquet("event_daily.parquet")

daily["day"] = pd.to_datetime(daily["day"])
daily["market_id"] = daily["market_id"].astype(str)
print("markets with trades:", daily["market_id"].nunique(), "of", len(sel["id"].unique()))


# 3. Build one series per family
def per_market(g):
    g = g.set_index("day")
    idx = pd.date_range(g.index.min(), g.index.max(), freq="D")
    g = g.reindex(idx)
    traded = g["n"].fillna(0) > 0
    close = g["close"].ffill()
    since = (~traded).groupby(traded.cumsum()).cumsum()      # days since last trade
    prev, prev_since = close.shift(1), since.shift(1)
    ok = lambda s: (s > EXT) & (s < 1 - EXT)
    dp_ok = traded & (prev_since <= STALE) & ok(close) & ok(prev)
    lv_ok = (since <= STALE) & ok(close)
    w = g["usd"].fillna(0).rolling(20, min_periods=1).sum().shift(1).fillna(0) + 1.0
    return pd.DataFrame({
        "dP": (close - prev).where(dp_ok),
        "level": close.where(lv_ok),
        "w": w,
    })


summary = []
for fam in FAMILIES:
    ids_f = set(sel.loc[sel["family"] == fam, "id"])
    dm = daily[daily["market_id"].isin(ids_f)]
    if dm.empty:
        continue
    allm = pd.concat([per_market(g) for _, g in dm.groupby("market_id")])
    allm.index.name = "day"
    allm = allm.reset_index()
    allm["wdp"] = allm["dP"] * allm["w"]
    allm["wlv"] = allm["level"] * allm["w"]
    num_d = allm.groupby("day")["wdp"].sum(min_count=1)
    den_d = allm[allm["dP"].notna()].groupby("day")["w"].sum()
    num_l = allm.groupby("day")["wlv"].sum(min_count=1)
    den_l = allm[allm["level"].notna()].groupby("day")["w"].sum()
    out = pd.DataFrame({"dP": num_d / den_d, "pcut": num_l / den_l})
    cal = pd.date_range(out.index.min(), out.index.max(), freq="D")
    out = out.reindex(cal)
    out["pcut"] = out["pcut"].ffill()
    out["dX"] = out["dP"]
    out["E"] = out["pcut"]
    out["meeting"] = fam
    out.index.name = "day"
    out = out.dropna(subset=["pcut"])
    out.to_csv(f"event_{fam}.csv")

    wd = out.index[out.index.dayofweek < 5]
    have = out["dP"].notna() & (out.index.dayofweek < 5)
    summary.append({
        "family": fam,
        "markets": dm["market_id"].nunique(),
        "first": out.index.min().date(),
        "last": out.index.max().date(),
        "weekdays": len(wd),
        "weekdays with dP": int(have.sum()),
        "share with dP": round(have.sum() / max(len(wd), 1), 2),
        "dP std": round(out["dP"].std(), 4),
    })

print("\nCoverage")
print(pd.DataFrame(summary).to_string(index=False))
print("\nWrote event_<family>.csv for each family above.")