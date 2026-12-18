from pathlib import Path
import pandas as pd


def prepare_time_series(
    input_path: Path,
    output_path: Path,
    expected_step_days: int = 1,
) -> pd.DataFrame:
    """Load, validate, sort by (sku, date), and run causal gap detection."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")

    df = pd.read_csv(input_path, dtype={"sku": str})

    if df.empty:
        raise ValueError("Input dataset is empty.")

    required_cols = {"date", "sku", "units", "promotion"}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns: {sorted(missing_cols)}")

    out = df.copy()
    out["sku"] = out["sku"].astype(str)
    out["date"] = pd.to_datetime(out["date"], errors="raise")

    # Enforce basic data constraints before writing output
    if (out["units"] < 0).any():
        raise ValueError("Constraint violation: negative units detected.")
    if not out["promotion"].isin([0, 1]).all():
        raise ValueError("Constraint violation: promotion must be 0 or 1.")

    # Deterministic sort and deduplication
    out = (
        out.sort_values(["sku", "date"], kind="mergesort")
        .drop_duplicates(subset=["sku", "date"], keep="first")
        .reset_index(drop=True)
    )

    # Causal gap detection: compare only against the prior observed date per SKU
    prev_date = out.groupby("sku", sort=False)["date"].shift(1)
    days_since_prev = (out["date"] - prev_date).dt.days

    out["days_since_prev_obs"] = days_since_prev
    out["has_gap_before"] = (days_since_prev > expected_step_days).fillna(False)
    out["missing_periods_before"] = (
        (days_since_prev - expected_step_days)
        .clip(lower=0)
        .fillna(0)
        .astype(int)
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_path, index=False)
    return out


if __name__ == "__main__":
    prepare_time_series(
        input_path=Path("data/practice-data.csv"),
        output_path=Path("output/clean_series.csv"),
        expected_step_days=1,
    )
    print("Done: saved output/clean_series.csv")
