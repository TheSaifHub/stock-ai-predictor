"""D30 follow-up diagnostics (profiling only): is volume regular, what changed in 2019, and how do
keyword counts look if the obviously noisy terms are removed or restricted to business/india categories?
Run: venv/Scripts/python.exe -I src/toi_profile_extra.py   (appends section 7 to results/news/toi_profile.md)"""
import re
import numpy as np
import pandas as pd
import toi_profile as tp  # same keyword regexes

raw = pd.read_csv(tp.SRC, dtype=str, keep_default_na=False)
raw["date"] = pd.to_datetime(raw.publish_date, format="%Y%m%d")
raw["year"] = raw.date.dt.year
raw["top"] = raw.headline_category.str.split(".").str[0]
out = []
P = lambda s="": (print(s, flush=True), out.append(s))
P("\n## 7. Follow-up diagnostics\n")

# a) regularity of daily volume
dc = raw.groupby(["year", "date"]).size().rename("n").reset_index()
g = dc.groupby("year").n
reg = pd.DataFrame({"mean": g.mean().round(1), "std": g.std().round(1), "min": g.min(), "max": g.max(),
                    "cv": (g.std() / g.mean()).round(3)}).reset_index()
P("Daily headline counts per publish date, by year (a near-constant count of ~700 in 2012-2018 and ~500 in 2019-2022 "
  "looks like a per-day sampling cap in how the dataset was built, not like real newsroom volume):\n")
P(tp.md_table(reg))

# b) composition change in 2019
comp = raw[raw.year.isin([2017, 2018, 2019, 2020])].groupby(["year", "top"]).size().unstack(0).fillna(0).astype(int)
comp["chg_2018_to_2019"] = comp[2019] - comp[2018]
P("\nTop-level categories, headline counts 2017-2020 (largest 2018->2019 changes):\n")
P(tp.md_table(comp.sort_values("chg_2018_to_2019").head(6).reset_index()))
P("\n(and the largest increases)\n")
P(tp.md_table(comp.sort_values("chg_2018_to_2019").tail(3).reset_index()))

# c) keyword hits under cleaner definitions
txt = raw.headline_text
base = txt.str.contains(tp.RX_CI) | txt.str.contains(tp.RX_CS)
no_noisy = (txt.str.contains(tp.RX_CI) | txt.str.contains(re.compile(r"\b(?:RBI|SEBI|GDP|FII|FIIs|IMF)\b"))) & ~txt.str.contains(r"\bFed Cup\b|\bGST Rd\b|\bGST Road\b", regex=True)
no_noisy = no_noisy & ~txt.str.contains(r"\bbudget\b", flags=re.I, regex=True) | (no_noisy & txt.str.contains(r"\b(?:Union|Rail|Railway|Economic Survey)\b.{0,20}\bbudget\b|\bbudget\b.{0,25}\b(?:deficit|Sensex|Nifty|Jaitley|Chidambaram|Sitharaman|Mukherjee)\b", flags=re.I, regex=True))
biz = raw.top.isin(["business"])
biz_or_india = raw.top.isin(["business", "india", "edit-page", "unknown"])
tab = pd.DataFrame({
    "A_full_list": raw[base].groupby("year").size(),
    "B_no_GST_FedCup_loose_budget": raw[no_noisy].groupby("year").size(),
    "C_full_list_in_business_only": raw[base & biz].groupby("year").size(),
    "D_full_list_business_india_editpage_unknown": raw[base & biz_or_india].groupby("year").size(),
    "all_headlines": raw.groupby("year").size(),
    "business_headlines": raw[biz].groupby("year").size(),
}).fillna(0).astype(int)
tab["A_per_1000"] = (tab.A_full_list / tab.all_headlines * 1000).round(1)
tab["C_per_1000_business"] = (tab.C_full_list_in_business_only / tab.business_headlines.replace(0, np.nan) * 1000).round(1)
P("\nKeyword headlines per year under four definitions (A = D30 list as profiled; B = drop GST, Fed Cup, and 'budget' unless it is Union/Rail/Economic Survey/finance-context; "
  "C = only top-level category `business`; D = business, india, edit-page or unknown):\n")
P(tp.md_table(tab.reset_index()))
with open(tp.OUT_MD, "a", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
tab.reset_index().to_csv("results/news/toi_keyword_definitions_per_year.csv", index=False)
