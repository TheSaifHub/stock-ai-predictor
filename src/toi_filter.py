import csv
import re
from bisect import bisect_right
from collections import Counter
from datetime import date
from pathlib import Path
from random import Random


DATA = Path(__file__).resolve().parents[1] / "data"
KEYWORDS = re.compile(
    r"\b(?:(?i:repo rate|reverse repo|sensex|nifty|inflation|rupee|crude oil|"
    r"stock market|share market|interest rate|monetary policy|fiscal deficit|"
    r"forex|disinvestment|(?:union|rail|railway|interim) budget|economic survey)"
    r"|RBI|SEBI|GDP|FII|FIIs|IMF)\b"
)


INDEX = r"\b(?:sensex|nifty)(?:\s+50\b)?"
MOVE = (r"\b(?:ris(?:e[sn]?|ing)|rose|falls?|fell|surge[sd]?|slump[sed]*|gain(?:s|ed)?|"
        r"loss(?:es)?|los(?:es?|t)|points?|pts|clos(?:e[sd]?|ing)|ends?|opens?|"
        r"jumps?|jumped|soars?|soared|slips?|slipped|dip(?:s|ped)?|drop(?:s|ped)?|"
        r"rall(?:y|ies|ied)|tumbles?|plunges?|crash(?:es|ed)?|sinks?|slides?|"
        r"up|down|higher|lower|flat|cross(?:es|ed)?|breach(?:es|ed)?|"
        r"record high|all.time high|above|below|rebounds?|recovers?)\b")
REPORT = re.compile(INDEX + r"\b(?:[\s,:;-]+[\w.%+-]+){0,3}[\s,:;-]+" + MOVE
                    + r"|\b(?:rise|fall|surge|slump|gains?|losses|rally|crash) (?:in|of) (?:the )?"
                    + INDEX + r"\b", re.I)


def trading_day(calendar, published):
    index = bisect_right(calendar, published) - 1
    if not 0 <= index < len(calendar) - 1:
        raise ValueError(f"No complete trading-date pair for {published}")
    assert calendar[index] <= published < calendar[index + 1]
    return calendar[index]


def keep_category(category):
    return category.partition(".")[0] not in {"city", "sports"}


def self_test():
    calendar = ["2021-01-22", "2021-01-25", "2021-01-27"]
    for published, expected in [
        ("2021-01-22", "2021-01-22"),
        ("2021-01-23", "2021-01-22"),
        ("2021-01-26", "2021-01-25"),
    ]:
        assert trading_day(calendar, published) == expected
    assert all(KEYWORDS.search(title) for title in (
        "UNION Budget", "Railway budget", "Economic Survey", "FIIs", "Crude Oil"
    ))
    assert not any(KEYWORDS.search(title) for title in (
        "city budget", "GST", "Fed Cup", "rbi", "niftyness", "Federal Reserve"
    ))
    assert keep_category("unknown") and keep_category("business.india-business")
    assert REPORT.search("Sensex surges 594 points")
    assert not REPORT.search("SEBI reviews Sensex membership")
    assert not any(map(keep_category, ("city", "city.delhi", "sports.tennis")))


def build_filter():
    self_test()
    with (DATA / "clean_sensex_data.csv").open(newline="", encoding="utf-8-sig") as source:
        calendar = sorted({row["Date"] for row in csv.DictReader(source)})
    external = DATA / "external"
    output = external / "toi_filtered.csv"
    previous = None
    seen = set()
    totals = Counter()
    samples = {"excluded": [], "kept": []}
    first_date = None
    covered = set()
    examples = {"weekend": {}, "weekday closure": {}}
    total = unique = allowed = matched = 0
    with (external / "india-news-headlines.csv").open(encoding="utf-8-sig", newline="") as source, \
            output.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(("date", "trading_day", "category", "headline"))
        for row in csv.DictReader(source):
            raw = row["publish_date"]
            if raw != previous:
                if previous is not None and raw < previous:
                    raise ValueError("Expected TOI rows in publication-date order")
                published = date.fromisoformat(f"{raw[:4]}-{raw[4:6]}-{raw[6:]}")
                if first_date is None:
                    first_date = published.isoformat()
                mapped = trading_day(calendar, published.isoformat())
                previous = raw
                seen.clear()
            total += 1
            headline = row["headline_text"]
            if headline in seen:
                continue
            seen.add(headline)
            unique += 1
            totals[mapped] += 1
            category = row["headline_category"]
            if not keep_category(category):
                continue
            allowed += 1
            if not KEYWORDS.search(headline):
                continue
            matched += 1
            if REPORT.search(headline):
                samples["excluded"].append(headline)
                continue
            samples["kept"].append(headline)
            writer.writerow((published, mapped, category, headline))
            covered.add(mapped)
            if published.year >= 2008 and mapped != published.isoformat():
                group = examples["weekend" if published.weekday() >= 5 else "weekday closure"]
                if len(group) < 2:
                    group.setdefault(published, (mapped, headline))
    output.with_suffix(".tmp").replace(output)
    period = {day for day in calendar if "2008-01-01" <= day <= "2021-12-31"}
    hits = len(covered & period)
    print(f"Self-test passed. Raw {total:,}; unique {unique:,}; categories {allowed:,}; "
          f"keywords {matched:,}; excluded {len(samples['excluded']):,}; kept {len(samples['kept']):,}.")
    for label, group in examples.items():
        for sample_date, (mapped, headline) in group.items():
            print(f"{label}: {sample_date} -> {mapped}: {headline}")
    print(f"Coverage 2008-2021: {hits:,}/{len(period):,} ({hits / len(period):.2%})")
    for label, headlines in samples.items():
        for headline in Random(42).sample(headlines, 10):
            print(f"{label}: {headline}")
    return calendar, totals, first_date, published


if __name__ == "__main__":
    build_filter()
