import csv
from collections import defaultdict
from datetime import timedelta
from statistics import mean

from news_sentiment import get_sentiment
from toi_filter import DATA, build_filter, trading_day


def main():
    calendar, totals, first_date, last_date = build_filter()
    headlines = defaultdict(list)
    with (DATA / "external" / "toi_filtered.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            assert row["trading_day"] == trading_day(calendar, row["date"])
            headlines[row["trading_day"]].append(row["headline"])

    annual = defaultdict(list)
    end_exclusive = (last_date + timedelta(days=1)).isoformat()
    output = DATA / "news_features.csv"
    with output.with_suffix(".tmp").open("w", newline="", encoding="utf-8") as target:
        writer = csv.writer(target)
        writer.writerow(("Date", "mean_sentiment", "headline_share", "has_news"))
        for day, next_day in zip(calendar, calendar[1:]):
            if day < first_date or next_day > end_exclusive:
                continue
            selected = headlines[day]
            score, _tags = get_sentiment(selected)
            assert len(selected) <= totals[day]
            assert (score is None) == (not selected)
            share = len(selected) / totals[day] if totals[day] else None
            writer.writerow((day, score, share, int(bool(selected))))
            annual[day[:4]].append(score)
    output.with_suffix(".tmp").replace(output)
    for year, scores in annual.items():
        observed = [score for score in scores if score is not None]
        average = f"{mean(observed):+.4f}" if observed else "missing"
        print(f"{year} {average} {len(observed) / len(scores):.2%}")
    for published in ("2008-01-05", "2008-02-02", "2008-03-06", "2008-03-20"):
        print(f"{published} -> {trading_day(calendar, published)}")


if __name__ == "__main__":
    main()
