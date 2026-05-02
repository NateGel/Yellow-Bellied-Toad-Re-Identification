"""
extract_patterns.py
-------------------
Dumps all segmented belly-pattern images from the SQLite database to disk
and writes a metadata CSV for downstream use.

Output layout:
    extracted/
        patterns/
            {individual_id}/
                {element_id}_{year}.jpg       # grayscale pattern
        color_patterns/
            {individual_id}/
                {element_id}_{year}.jpg       # color pattern
        metadata.csv

Run:
    python data/extract_patterns.py
    python data/extract_patterns.py --db path/to/other.sqlite --out extracted
"""

import argparse
import base64
import csv
import sqlite3
from pathlib import Path

from tqdm import tqdm

DB_DEFAULT = Path(__file__).parent.parent / "Data" / "project-db_gbu-test-big.sqlite"
OUT_DEFAULT = Path(__file__).parent.parent / "extracted"

QUERY = """
SELECT
    element_id,
    individual_id,
    observation_utc_timestamp,
    head_body_length,
    mass,
    gender_feature,
    quality,
    place_name,
    pattern_image_src,
    color_pattern_image_src
FROM elements
WHERE class_name = 'Capture'
  AND individual_id IS NOT NULL
ORDER BY individual_id, observation_utc_timestamp
"""

META_FIELDS = [
    "element_id",
    "individual_id",
    "year",
    "observation_utc_timestamp",
    "head_body_length",
    "mass",
    "gender_feature",
    "quality",
    "place_name",
    "pattern_path",
    "color_pattern_path",
    "has_pattern",
    "has_color_pattern",
]


def decode_image(data_uri: str) -> bytes | None:
    """Strip the data:…;base64, prefix and return raw bytes, or None if empty."""
    if not data_uri:
        return None
    try:
        _, encoded = data_uri.split(",", 1)
        return base64.b64decode(encoded)
    except Exception:
        return None


def save_image(raw: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)


def extract(db_path: Path, out_dir: Path, overwrite: bool = False) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    patterns_dir = out_dir / "patterns"
    color_dir = out_dir / "color_patterns"
    meta_path = out_dir / "metadata.csv"

    conn = sqlite3.connect(db_path)
    rows = conn.execute(QUERY).fetchall()
    conn.close()

    print(f"Found {len(rows)} capture records with individual IDs.")

    with meta_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=META_FIELDS)
        writer.writeheader()

        for row in tqdm(rows, desc="Extracting"):
            (
                element_id,
                individual_id,
                obs_ts,
                hbl,
                mass,
                gender,
                quality,
                place,
                pattern_src,
                color_src,
            ) = row

            year = obs_ts[:4] if obs_ts else "unknown"
            stem = f"{element_id}_{year}"

            pattern_rel = Path("patterns") / str(individual_id) / f"{stem}.jpg"
            color_rel = Path("color_patterns") / str(individual_id) / f"{stem}.jpg"

            pattern_abs = out_dir / pattern_rel
            color_abs = out_dir / color_rel

            # --- grayscale pattern ---
            has_pattern = False
            if pattern_src:
                raw = decode_image(pattern_src)
                if raw:
                    if overwrite or not pattern_abs.exists():
                        save_image(raw, pattern_abs)
                    has_pattern = True

            # --- color pattern ---
            has_color = False
            if color_src:
                raw = decode_image(color_src)
                if raw:
                    if overwrite or not color_abs.exists():
                        save_image(raw, color_abs)
                    has_color = True

            writer.writerow(
                {
                    "element_id": element_id,
                    "individual_id": individual_id,
                    "year": year,
                    "observation_utc_timestamp": obs_ts,
                    "head_body_length": hbl,
                    "mass": mass,
                    "gender_feature": gender,
                    "quality": quality,
                    "place_name": place,
                    "pattern_path": str(pattern_rel) if has_pattern else "",
                    "color_pattern_path": str(color_rel) if has_color else "",
                    "has_pattern": has_pattern,
                    "has_color_pattern": has_color,
                }
            )

    print(f"\nDone. Images saved under: {out_dir}")
    print(f"Metadata CSV:            {meta_path}")

    # Quick summary
    import pandas as pd
    df = pd.read_csv(meta_path)
    print(f"\nIndividuals: {df['individual_id'].nunique()}")
    print(f"With pattern image:       {df['has_pattern'].sum()}")
    print(f"With color pattern image: {df['has_color_pattern'].sum()}")
    print(f"Year range: {df['year'].min()} – {df['year'].max()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract belly patterns from SQLite DB.")
    parser.add_argument("--db", type=Path, default=DB_DEFAULT, help="Path to SQLite database")
    parser.add_argument("--out", type=Path, default=OUT_DEFAULT, help="Output directory")
    parser.add_argument("--overwrite", action="store_true", help="Re-extract even if files exist")
    args = parser.parse_args()

    if not args.db.exists():
        raise FileNotFoundError(f"Database not found: {args.db}")

    extract(args.db, args.out, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
