"""
Phase 2 cleaning script for the SENSEX Market Direction Predictor.

Regenerates data/clean_sensex_data.csv from the read-only raw file at any time.
Run: venv/Scripts/python.exe src/clean_data.py

Decisions made here are logged in DECISIONS.md -- read that alongside this file
for the *why*, not just the *what*.
"""

import numpy as np
import pandas as pd

RAW_PATH = "data/SENSEX_01012000_02092026.csv"
OUTPUT_PATH = "data/clean_sensex_data.csv"

# Raw column -> clean column, matching the schema already documented in CLAUDE.md
COLUMN_RENAME = {
    "Date": "Date",
    "Open": "Open",
    "High": "High",
    "Low": "Low",
    "Close": "Close",
    "Points Change": "Points_Change",
    "Change(%)": "Change",
    "Volume(Cr.)": "Volume_Cr",
    "Turnover (Rs.Cr.)": "Turnover_Rs_Cr",
    "P/E": "PE",
    "P/B": "PB",
    "Div Yield": "Div_Yield",
}

# A missing run this short or shorter is treated as an isolated data-provider glitch
# and linearly interpolated; longer runs are treated as a structural "not collected
# yet" era and left NaN. Verified against this exact dataset (see DECISIONS.md):
# every historical-era gap is >=6 trading days, every scattered modern-era gap is <=3.
SHORT_GAP_MAX_DAYS = 5


def load_raw(path: str = RAW_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def _run_lengths(is_missing: pd.Series) -> pd.Series:
    """For each row inside a run of consecutive True values, return that run's length."""
    block_id = (is_missing != is_missing.shift()).cumsum()
    return is_missing.groupby(block_id).transform("size").where(is_missing, 0)


def _clean_numeric_with_gap_flag(df: pd.DataFrame, col: str, flag_col: str) -> None:
    """
    Converts a '-'-placeholder numeric column to float in place, adds an
    `<col>_available` flag marking rows where the ORIGINAL value was present
    (0 for both the structural gap and the interpolated scattered gaps -- the
    flag is about data provenance, not about whether a value ended up in the
    final column), and linearly interpolates only short (<= SHORT_GAP_MAX_DAYS)
    runs of missing values, leaving long structural runs as NaN.
    """
    was_missing = df[col] == "-"
    df[col] = pd.to_numeric(df[col].replace("-", np.nan), errors="raise")
    was_missing = was_missing | df[col].isna()

    df[flag_col] = (~was_missing).astype(int)

    run_len = _run_lengths(was_missing)
    short_gap = was_missing & (run_len <= SHORT_GAP_MAX_DAYS)

    interpolated = df[col].interpolate(method="linear", limit_direction="both")
    df.loc[short_gap, col] = interpolated[short_gap]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.rename(columns=COLUMN_RENAME).copy()

    df["Date"] = pd.to_datetime(df["Date"], format="%d-%B-%Y")
    df = df.sort_values("Date").reset_index(drop=True)

    n_dup_rows = df.duplicated().sum()
    n_dup_dates = df["Date"].duplicated().sum()
    if n_dup_rows or n_dup_dates:
        raise ValueError(
            f"Unexpected duplicates found (rows={n_dup_rows}, dates={n_dup_dates}); "
            "Phase 1 profiling found none -- investigate before proceeding."
        )

    _clean_numeric_with_gap_flag(df, "Volume_Cr", "Volume_Cr_available")
    _clean_numeric_with_gap_flag(df, "Turnover_Rs_Cr", "Turnover_Rs_Cr_available")

    df["Date"] = df["Date"].dt.strftime("%Y-%m-%d")

    ordered_cols = [
        "Date", "Open", "High", "Low", "Close", "Points_Change", "Change",
        "Volume_Cr", "Volume_Cr_available",
        "Turnover_Rs_Cr", "Turnover_Rs_Cr_available",
        "PE", "PB", "Div_Yield",
    ]
    return df[ordered_cols]


def summarize(df: pd.DataFrame, label: str) -> None:
    print(f"--- {label} ---")
    print(f"Rows: {len(df)}, Columns: {df.shape[1]}")
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        print("Missing values: none")
    else:
        print("Missing values:")
        for col, n in missing.items():
            print(f"  {col}: {n} ({n / len(df) * 100:.2f}%)")
    print()


def main() -> None:
    raw = load_raw()
    summarize(raw.replace("-", np.nan), "BEFORE cleaning (raw, '-' treated as missing)")

    cleaned = clean(raw)
    summarize(cleaned, "AFTER cleaning")

    cleaned.to_csv(OUTPUT_PATH, index=False)
    print(f"Saved cleaned data to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
