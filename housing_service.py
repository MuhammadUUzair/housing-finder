"""
Take-Home Exercise Starter: Pure Pandas + NumPy + SQLite service
================================================================
Fill in each `# TODO` below using the hints, then verify with:
  pytest -v week2/day2/04_takehome_karachi_housing/tests/test_housing.py
"""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

# Use this mapping in Task 1 to standardize messy raw neighborhood strings
AREA_MAP = {
    "dha phase 6": "DHA Phase 6",
    "dha-6": "DHA Phase 6",
    "clifton": "Clifton",
    "pechs": "PECHS",
    "gulshan-e-iqbal": "Gulshan-e-Iqbal",
    "gulshan": "Gulshan-e-Iqbal",
    "north nazimabad": "North Nazimabad",
    "bahria town": "Bahria Town",
}

MATCH_FEATURE_COLS = ["bedrooms", "sqft", "price_crore"]


def run_housing_etl(
    areas_df: pd.DataFrame,
    raw_listings_df: pd.DataFrame,
    db_path: Path,
) -> tuple[pd.DataFrame, dict]:
    """
    Task 1: Build a repeatable (idempotent) ETL pipeline.
    - Input:  untouched areas_df (6 rows) and raw_listings_df (23 rows)
    - Output: (clean_df with 20 rows, report dict) + SQLite DB + quality_report.json
    """
    db_path = Path(db_path)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    clean = raw_listings_df.copy()
    report: dict = {"raw_listings": len(raw_listings_df)}

    # 1. Remove duplicate listing_id rows
    before_dedup = len(clean)
    clean = clean.drop_duplicates(subset=["listing_id"], keep="first").copy()
    report["duplicates_removed"] = before_dedup - len(clean)

    # 2. Normalize area_raw -> area_name via AREA_MAP, then attach area_id
    areas_clean = areas_df.copy()
    areas_clean["area_name"] = areas_clean["area_name"].astype(str).str.strip()
    area_lookup = dict(zip(areas_clean["area_name"], areas_clean["area_id"]))

    clean["area_name"] = (
        clean["area_raw"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(AREA_MAP)
    )
    clean["area_id"] = clean["area_name"].map(area_lookup)
    clean = clean[clean["area_name"].notna() & clean["area_id"].notna()].copy()

    # Coerce numeric fields without dropping blank year_built rows
    for col in ["bedrooms", "baths", "sqft", "price_crore", "year_built"]:
        if col in clean.columns:
            clean[col] = pd.to_numeric(clean[col], errors="coerce")

    # 3. Drop impossible negative/zero prices (price_crore <= 0)
    neg_mask = clean["price_crore"].isna() | (clean["price_crore"] <= 0)
    report["negative_prices_dropped"] = int(neg_mask.sum())
    clean = clean[~neg_mask].copy()

    # 4. Drop extreme upper outliers above Q3 + 1.5 * IQR
    q1 = clean["price_crore"].quantile(0.25)
    q3 = clean["price_crore"].quantile(0.75)
    upper = q3 + 1.5 * (q3 - q1)
    outlier_mask = clean["price_crore"] > upper
    report["outlier_prices_dropped"] = int(outlier_mask.sum())
    clean = clean[~outlier_mask].copy()

    # 5. Keep rows with blank year_built (no blind dropna())
    report["missing_year_built_kept"] = int(clean["year_built"].isna().sum())

    # Stretch: Price per Sq Ft (PKR)
    clean["price_per_sqft"] = np.round((clean["price_crore"] * 10_000_000.0) / clean["sqft"], 0)

    clean["bedrooms"] = clean["bedrooms"].astype(int)
    clean["baths"] = clean["baths"].astype(int)

    keep_cols = [
        "listing_id",
        "title",
        "area_id",
        "area_name",
        "bedrooms",
        "baths",
        "sqft",
        "price_crore",
        "price_per_sqft",
        "year_built",
    ]
    clean = clean[keep_cols].reset_index(drop=True)
    report["clean_listings"] = int(len(clean))

    # 6. Write areas and listings to SQLite and save quality_report.json
    with sqlite3.connect(db_path) as conn:
        areas_clean.to_sql("areas", conn, if_exists="replace", index=False)
        clean.to_sql("listings", conn, if_exists="replace", index=False)

    report_path = db_path.parent / "quality_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return clean, report


def query_all_listings(db_path: Path) -> pd.DataFrame:
    """Task 2a: Return all clean listings joined with neighborhood `zone` from SQLite."""
    sql = """
    SELECT
        l.listing_id,
        l.title,
        a.area_name,
        a.zone,
        l.bedrooms,
        l.baths,
        l.sqft,
        l.price_crore,
        l.price_per_sqft,
        l.year_built
    FROM listings AS l
    INNER JOIN areas AS a
        ON l.area_id = a.area_id
    ORDER BY l.listing_id ASC
    """
    with sqlite3.connect(Path(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def query_area_summary(db_path: Path, min_listings: int = 1) -> pd.DataFrame:
    """Task 2b: INNER JOIN + GROUP BY + parameterized HAVING COUNT(l.listing_id) >= ?."""
    sql = """
    SELECT
        a.area_name,
        a.zone,
        COUNT(l.listing_id) AS listing_count,
        ROUND(AVG(l.price_crore), 2) AS avg_price_crore,
        ROUND(AVG(l.sqft), 0) AS avg_sqft
    FROM areas AS a
    INNER JOIN listings AS l
        ON a.area_id = l.area_id
    GROUP BY a.area_name, a.zone
    HAVING COUNT(l.listing_id) >= ?
    ORDER BY avg_price_crore DESC
    """
    with sqlite3.connect(Path(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=(min_listings,))


def query_empty_areas(db_path: Path) -> pd.DataFrame:
    """Task 2c: LEFT JOIN + WHERE l.listing_id IS NULL to find areas with zero listings."""
    sql = """
    SELECT
        a.area_id,
        a.area_name,
        a.zone
    FROM areas AS a
    LEFT JOIN listings AS l
        ON a.area_id = l.area_id
    WHERE l.listing_id IS NULL
    ORDER BY a.area_id ASC
    """
    with sqlite3.connect(Path(db_path)) as conn:
        return pd.read_sql_query(sql, conn)


def find_similar_homes(
    listings_df: pd.DataFrame,
    target_bedrooms: int,
    target_sqft: int,
    target_price_crore: float,
    top_n: int = 5,
) -> pd.DataFrame:
    """
    Task 3: Rank the closest matching Karachi homes by [bedrooms, sqft, price_crore].
    Uses min-max scaling (0..1) + Euclidean distance (`np.linalg.norm(home_vec - target_vec)`).
    """
    if listings_df.empty:
        return listings_df.copy()

    raw_matrix = listings_df[MATCH_FEATURE_COLS].to_numpy(dtype=np.float64)

    col_min = raw_matrix.min(axis=0)
    col_max = raw_matrix.max(axis=0)
    safe_span = np.where(col_max - col_min == 0, 1.0, col_max - col_min)
    norm_matrix = (raw_matrix - col_min) / safe_span

    target_raw = np.array(
        [float(target_bedrooms), float(target_sqft), float(target_price_crore)],
        dtype=np.float64,
    )
    target_norm = (target_raw - col_min) / safe_span

    max_dist = float(np.sqrt(len(MATCH_FEATURE_COLS)))
    match_scores: list[float] = []
    distances: list[float] = []

    for i in range(len(norm_matrix)):
        dist = float(np.linalg.norm(norm_matrix[i] - target_norm))
        match_pct = round(max(0.0, 1.0 - dist / max_dist) * 100.0, 1)
        distances.append(round(dist, 4))
        match_scores.append(match_pct)

    ranked = listings_df.copy()
    ranked["euclidean_dist"] = distances
    ranked["match_pct"] = match_scores
    ranked = ranked.sort_values(
        by=["match_pct", "euclidean_dist"],
        ascending=[False, True],
    )
    return ranked.head(top_n).reset_index(drop=True)