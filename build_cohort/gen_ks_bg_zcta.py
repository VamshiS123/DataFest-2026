"""
Build KS block-group GEOID (12) → ZCTA5 (2020) using Tiger centroids in tigercensuscodes.csv
and national 2020 ZCTA cartographic boundaries (pygris). Run once after data updates:

  python -m build_cohort.gen_ks_bg_zcta
"""

from __future__ import annotations

import sys

import geopandas as gpd
import polars as pl
import pygris
from shapely.geometry import Point

from .cohort_config import CSV_TIGER, KS_GEOID12_ZCTA_PARQUET


def main() -> None:
    tiger = pl.read_csv(
        CSV_TIGER,
        null_values="NA",
        columns=["GEOID", "CENTLAT", "CENTLON"],
        infer_schema_length=5000,
    ).with_columns(
        pl.col("GEOID").cast(pl.Utf8).str.replace_all(r"\.0$", "").str.strip_chars().alias("_raw"),
    )
    tiger = tiger.with_columns(
        pl.col("_raw").str.replace_all(r"[^0-9]", "").alias("_d"),
    )
    tiger = tiger.with_columns(
        pl.when(pl.col("_d").str.len_chars() >= 1)
        .then(pl.col("_d").str.zfill(12))
        .otherwise(None)
        .alias("geoid12"),
    )
    tiger = tiger.filter(pl.col("geoid12").is_not_null())
    tiger = tiger.with_columns(
        pl.col("CENTLAT").cast(pl.Float64, strict=False),
        pl.col("CENTLON").cast(pl.Float64, strict=False),
    )
    pdf = tiger.select(["geoid12", "CENTLAT", "CENTLON"]).to_pandas()
    pdf = pdf.dropna(subset=["CENTLAT", "CENTLON"])
    geom = [Point(lon, lat) for lon, lat in zip(pdf["CENTLON"], pdf["CENTLAT"], strict=False)]
    pts = gpd.GeoDataFrame(pdf[["geoid12"]], geometry=geom, crs="EPSG:4326")

    print("Loading national 2020 ZCTAs (cartographic boundary)…", file=sys.stderr)
    zcta = pygris.zctas(year=2020, cb=True)
    zcta = zcta[["ZCTA5CE20", "geometry"]].copy()
    if zcta.crs != pts.crs:
        zcta = zcta.to_crs(pts.crs)

    j = pts.sjoin(zcta, how="left", predicate="within")
    if j.index.duplicated().any():
        j = j[~j.index.duplicated(keep="first")]
    j = j.rename(columns={"ZCTA5CE20": "patient_home_zcta5"})

    out = pl.from_pandas(j[["geoid12", "patient_home_zcta5"]])
    n_miss = int(out["patient_home_zcta5"].null_count())
    if n_miss:
        print(f"Warning: {n_miss} / {out.height} BG centroids did not fall in a ZCTA polygon.", file=sys.stderr)

    KS_GEOID12_ZCTA_PARQUET.parent.mkdir(parents=True, exist_ok=True)
    out.write_parquet(KS_GEOID12_ZCTA_PARQUET)
    print(f"Wrote {KS_GEOID12_ZCTA_PARQUET} ({out.height} rows)", file=sys.stderr)


if __name__ == "__main__":
    main()
