
import argparse

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--seuil", type=int, default=2018)
ap.add_argument("--seed", type=int, default=42)
args = ap.parse_args()

idx = pd.read_parquet("data/clean_index.parquet")
df = idx[idx.keep].copy()
phish = df.label == "phishing"
dated = phish & df.year_copyright.notna()

df["rq2_period"] = None
df.loc[dated & (df.year_copyright <= args.seuil), "rq2_period"] = "ancienne"
df.loc[dated & (df.year_copyright > args.seuil), "rq2_period"] = "recente"

# Légitimes : même part "ancienne" que chez les phishing datés
share_old = (df.rq2_period == "ancienne").sum() / dated.sum()
rng = np.random.default_rng(args.seed)
legit = df.label == "legitimate"
df.loc[legit, "rq2_period"] = np.where(rng.random(legit.sum()) < share_old, "ancienne", "recente")

print(f"Seuil : copyright <= {args.seuil} = ancienne ; part ancienne = {share_old:.2f}")
print(pd.crosstab(df.rq2_period.fillna("hors RQ2"), df.label, margins=True).to_string())
print("\nAnnées de copyright des phishing par période :")
print(df[dated].groupby("rq2_period").year_copyright.agg(["min", "median", "max", "count"]).to_string())

df[["sample_id", "split", "label", "year_copyright", "rq2_period"]].to_parquet(
    "data/rq2_split.parquet", index=False)
print("\n-> data/rq2_split.parquet")
