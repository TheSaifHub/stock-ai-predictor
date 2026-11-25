"""
Shared sentiment-extraction module for the SENSEX Market Direction Predictor's
news pipeline. Imported by both src/news_backfill.py (historical) and the
Phase 5 live API, so training and inference score news identically -- see
CLAUDE.md's leakage/consistency rule for why that matters.

v1 uses VADER (vaderSentiment) -- a free, deterministic, rule-based sentiment
lexicon -- rather than an LLM API call. This is a deliberate cost-conscious
design choice (no API key, no per-call cost, fully offline/reproducible);
see DECISIONS.md for the full rationale and the known trade-off (VADER
doesn't understand context, sarcasm, or financial-domain nuance the way an
LLM would). The public interface is intentionally minimal and swappable:
callers only ever use `get_sentiment(headlines) -> (score, tags)`, so an
LLM-based scorer could replace the internals later without touching callers.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()

# Coarse event tags via keyword matching, scoped to the categories CLAUDE.md
# calls out as plausibly index-moving. Deliberately simple (not a classifier)
# -- consistent with the v1 cost-conscious design of the whole module.
EVENT_TAG_KEYWORDS = {
    "rbi_policy": ["rbi", "reserve bank of india", "repo rate", "monetary policy"],
    "budget": ["union budget", "fiscal deficit", "finance minister", "budget 20"],
    "global_markets": ["federal reserve", "fed rate", "wall street", "dow jones",
                        "nasdaq", "crude oil", "china economy", "global market", "us markets"],
    "corporate_earnings": ["quarterly results", "earnings", "q1 results", "q2 results",
                            "q3 results", "q4 results", "profit rises", "profit falls"],
    "election_political": ["election", "parliament", "lok sabha", "government policy", "modi"],
}


def tag_events(headlines: list[str]) -> list[str]:
    combined = " ".join(headlines).lower()
    return [tag for tag, keywords in EVENT_TAG_KEYWORDS.items() if any(kw in combined for kw in keywords)]


def get_sentiment(headlines: list[str]) -> tuple[float | None, list[str]]:
    """
    headlines: list of headline strings to score together as one day's news.
    The LEAKAGE RULE (a date T's news feature may only use articles published
    on or before T) is enforced by the CALLER when it decides which headlines
    to pass in -- this function has no notion of dates and just scores
    whatever text it's given.

    Returns (score, tags):
      score: mean VADER compound score across headlines, in [-1, 1].
      tags:  event categories detected via keyword match (see EVENT_TAG_KEYWORDS).

    Returns (None, []) if `headlines` is empty. This is "no news available"
    and must be carried through as a missing value downstream -- never
    silently treated as neutral (0.0), per CLAUDE.md's fail-gracefully rule.
    """
    if not headlines:
        return None, []
    scores = [_analyzer.polarity_scores(h)["compound"] for h in headlines]
    score = sum(scores) / len(scores)
    return score, tag_events(headlines)


if __name__ == "__main__":
    # quick self-test
    positive = ["Sensex surges to record high as RBI cuts rates", "Markets rally on strong earnings"]
    negative = ["Sensex crashes amid global recession fears", "RBI warns of inflation risk, markets plunge"]
    print("positive headlines ->", get_sentiment(positive))
    print("negative headlines ->", get_sentiment(negative))
    print("no headlines ->", get_sentiment([]))
