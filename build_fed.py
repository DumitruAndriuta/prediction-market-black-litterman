import os
import re
import time

import duckdb
import pandas as pd
from huggingface_hub import get_token

HF_PATH = "hf://datasets/SII-WANGZJ/Polymarket_data/quant.parquet"

# 1. Find the Fed meeting markets (reuse the saved list if it exists)
if os.path.exists("fed_markets.csv"):
    fed = pd.read_csv("fed_markets.csv", dtype={"id": str})
else:
    m = pd.read_parquet("markets.parquet")
    q = m["question"].fillna("")

    fed = m[
        q.str.contains("Fed", case=True)
        & q.str.contains("interest rates", case=False)
        & q.str.contains("meeting", case=False)
        & (m["volume"] >= 200_000)
    ].copy()

    def parse(text):
        t = text.lower()
        mt = re.search(r"after (?:the )?(\w+) (\d{4}) meeting", t)
        meeting = f"{mt.group(1)} {mt.group(2)}" if mt else None
        bps = re.search(r"(\d+)\+? bps", t)
        n = int(bps.group(1)) if bps else None
        if "no change" in t:
            outcome = "hold"
        elif "decrease" in t:
            outcome = "cut50p" if (n or 0) >= 50 else "cut25"
        elif "increase" in t:
            outcome = "hike"
        else:
            outcome = None
        return pd.Series({"meeting": meeting, "outcome": outcome})

    fed = pd.concat([fed, fed["question"].apply(parse)], axis=1)
    fed = fed.dropna(subset=["meeting", "outcome"])
    fed["id"] = fed["id"].astype(str)
    fed.to_csv("fed_markets.csv", index=False)

print("fed markets:", len(fed), "| meetings:", fed["meeting"].nunique())

# 2. Connect to Hugging Face with your token
token = get_token()
if not token:
    raise SystemExit("No Hugging Face token found. Run: hf auth login")

con = duckdb.connect()
con.execute("SET http_retries = 8")
con.execute("SET http_retry_wait_ms = 2000")
con.execute("SET http_retry_backoff = 2")
con.execute(f"CREATE SECRET hf (TYPE HUGGINGFACE, TOKEN '{token}')")
con.register("ids", fed[["id"]])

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

# 3. Pull daily prices, retrying if Hugging Face rate limits us
daily = None
for attempt in range(1, 4):
    try:
        t0 = time.time()
        daily = con.execute(query).df()
        print("query time:", round(time.time() - t0), "seconds")
        break
    except Exception as e:
        print(f"attempt {attempt} failed: {str(e)[:200]}")
        if attempt < 3:
            print("waiting 70 seconds before retrying")
            time.sleep(70)

if daily is None:
    raise SystemExit("All attempts failed. See the fallback in the message.")

daily.to_parquet("fed_daily.parquet")

print("markets with trades:", daily["market_id"].nunique(), "of", len(fed))
print("rows:", len(daily))
print("first day:", daily["day"].min(), "| last day:", daily["day"].max())
print(daily.head())

# 4. Sanity check: the YES price should end near 0 or 1 once a market resolves
last = daily.sort_values("day").groupby("market_id").tail(1)
print("last close, share below 0.05 or above 0.95:",
      round(((last["close"] < 0.05) | (last["close"] > 0.95)).mean(), 2))