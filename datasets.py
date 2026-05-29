"""
biodiv_mapper.datasets
-----------------------
Per-dataset sufficiency checks and summary statistics extraction.

Each dataset handler implements two methods:
  count(geometry, data)  → int      number of valid observations in the geometry
  stats(geometry, data)  → dict     summary statistics

A result is considered "sufficient" when count() ≥ the configured threshold.

Supported DatasetKind values (str enum):

  GBIF         Point occurrences — GeoDataFrame with geometry column
  MODIS_NDVI   NDVI monthly raster — path to GeoTIFF (or list of paths)
  MODIS_LC     Land cover raster   — path to GeoTIFF (or list of paths)
  GHSL         Built-up raster     — path to GeoTIFF (or list of paths)
  CAMS         Air quality table   — DataFrame with lat, lon, date columns

Each dataset also declares its COARSEST_START level so the resolver knows
where to begin the hierarchy (e.g., CAMS resolution is ~80 km, so starting
at H3_R7 is wasteful).
"""

from __future__ import annotations

import logging
from enum import Enum
from pathlib import Path
from typing import Any, Union

import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
from shapely.geometry.base import BaseGeometry

from .exceptions import RasterReadError, UnsupportedDatasetError
from .result import ResolutionLevel

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Public enum
# ---------------------------------------------------------------------------

class DatasetKind(str, Enum):
    GBIF       = "gbif"
    MODIS_NDVI = "modis_ndvi"
    MODIS_LC   = "modis_lc"
    GHSL       = "ghsl"
    CAMS       = "cams"


# ---------------------------------------------------------------------------
# Default sufficiency thresholds
# ---------------------------------------------------------------------------

DEFAULT_THRESHOLDS: dict[DatasetKind, dict] = {
    DatasetKind.GBIF: {
        "min_obs": 10,                # occurrence records
    },
    DatasetKind.MODIS_NDVI: {
        "min_valid_pixels": 9,        # ~3×3 MODIS 1 km pixels
        "min_coverage_pct": 0.25,     # ≥25 % of the cell must have valid pixels
    },
    DatasetKind.MODIS_LC: {
        "min_valid_pixels": 9,
        "min_coverage_pct": 0.25,
    },
    DatasetKind.GHSL: {
        "min_valid_pixels": 9,
        "min_coverage_pct": 0.25,
    },
    DatasetKind.CAMS: {
        "min_obs": 6,                 # at least 6 monthly observations
    },
}

# Finest resolution level that makes sense for each dataset
DATASET_START_LEVEL: dict[DatasetKind, ResolutionLevel] = {
    DatasetKind.GBIF:       ResolutionLevel.H3_R7,   # point data, finest grain
    DatasetKind.MODIS_NDVI: ResolutionLevel.H3_R6,   # 1 km pixels → ~36 km² cell
    DatasetKind.MODIS_LC:   ResolutionLevel.H3_R7,   # 500 m pixels
    DatasetKind.GHSL:       ResolutionLevel.H3_R7,   # 100 m pixels
    DatasetKind.CAMS:       ResolutionLevel.H3_R4,   # ~80 km pixels → ~1 770 km² cell
}


# ---------------------------------------------------------------------------
# Dataset handlers
# ---------------------------------------------------------------------------

class _GBIFHandler:
    """
    GBIF occurrence records.
    *data* must be a GeoDataFrame with a Point geometry column (WGS-84).
    """

    def count(self, geometry: BaseGeometry, data: gpd.GeoDataFrame) -> int:
        if data is None or data.empty:
            return 0
        return int(data[data.geometry.within(geometry)].shape[0])

    def stats(
        self, geometry: BaseGeometry, data: gpd.GeoDataFrame
    ) -> dict[str, Any]:
        subset = data[data.geometry.within(geometry)]
        n = len(subset)
        if n == 0:
            return {"n_records": 0}

        out: dict[str, Any] = {"n_records": n}

        if "species" in subset.columns:
            out["n_species"]   = int(subset["species"].nunique())
            out["species_list"] = sorted(subset["species"].dropna().unique().tolist())

        if "year" in subset.columns:
            out["year_min"] = int(subset["year"].min())
            out["year_max"] = int(subset["year"].max())

        if "taxonRank" in subset.columns:
            out["taxon_rank_counts"] = subset["taxonRank"].value_counts().to_dict()

        return out


class _RasterHandler:
    """
    Generic raster handler for MODIS NDVI, MODIS LC, and GHSL.
    *data* can be:
      - a str or Path pointing to a single GeoTIFF
      - a list of str/Path (one per time step; all are aggregated)
    Uses rasterstats.zonal_stats for pixel counting.
    """

    def __init__(self, nodata_val: float | None = None) -> None:
        self._nodata = nodata_val

    def _zstats(
        self, geometry: BaseGeometry, path: str | Path
    ) -> dict[str, Any]:
        try:
            from rasterstats import zonal_stats  # lazy import
        except ImportError as exc:
            raise RasterReadError(
                "rasterstats is required for raster datasets. "
                "Install with: pip install rasterstats"
            ) from exc

        results = zonal_stats(
            [geometry],
            str(path),
            stats=["count", "nodata", "mean", "std", "min", "max"],
            nodata=self._nodata,
        )
        return results[0] if results else {}

    def count(
        self,
        geometry: BaseGeometry,
        data: Union[str, Path, list],
    ) -> int:
        paths = [data] if not isinstance(data, list) else data
        total = 0
        for p in paths:
            try:
                s = self._zstats(geometry, p)
                total += int(s.get("count") or 0)
            except Exception as exc:
                log.warning("Raster read failed for %s: %s", p, exc)
        return total

    def stats(
        self,
        geometry: BaseGeometry,
        data: Union[str, Path, list],
    ) -> dict[str, Any]:
        paths = [data] if not isinstance(data, list) else data
        all_stats: list[dict] = []
        for p in paths:
            try:
                s = self._zstats(geometry, p)
                s["path"] = str(p)
                all_stats.append(s)
            except Exception as exc:
                log.warning("Raster stats failed for %s: %s", p, exc)

        if not all_stats:
            return {"n_rasters": 0}

        counts = [s.get("count") or 0 for s in all_stats]
        means  = [s.get("mean")  for s in all_stats if s.get("mean") is not None]
        return {
            "n_rasters"         : len(all_stats),
            "total_valid_pixels": sum(counts),
            "mean_value"        : float(np.nanmean(means)) if means else None,
            "std_value"         : float(np.nanstd(means)) if len(means) > 1 else None,
        }


class _CAMSHandler:
    """
    CAMS air quality reanalysis.
    *data* must be a pandas DataFrame with columns:
        lat, lon, date (or year+month), and one or more metric columns
        (e.g. no2_ugm3, pm25_ugm3).
    Matching is done by spatial proximity (nearest grid cell centroid within
    *snap_deg* degrees of the geometry centroid).
    """

    def __init__(self, snap_deg: float = 0.5) -> None:
        self._snap = snap_deg

    def _subset(
        self, geometry: BaseGeometry, data: pd.DataFrame
    ) -> pd.DataFrame:
        if data is None or data.empty:
            return pd.DataFrame()
        centroid = geometry.centroid
        # Build bounding-box pre-filter for speed
        minx, miny, maxx, maxy = geometry.bounds
        buf = self._snap
        pre = data[
            (data["lon"] >= minx - buf) & (data["lon"] <= maxx + buf) &
            (data["lat"] >= miny - buf) & (data["lat"] <= maxy + buf)
        ].copy()
        if pre.empty:
            return pre
        # Keep only grid cells whose centroid is within the geometry or within snap
        pts = gpd.GeoDataFrame(
            pre,
            geometry=gpd.points_from_xy(pre["lon"], pre["lat"]),
            crs="EPSG:4326",
        )
        within = pts[pts.geometry.within(geometry)]
        if within.empty:
            # Nearest centroid fallback
            dists = pts.geometry.distance(centroid)
            nearest_idx = dists.idxmin()
            if dists[nearest_idx] <= self._snap:
                unique_cells = pts.loc[[nearest_idx], ["lat", "lon"]].drop_duplicates()
                within = pts[
                    pts["lat"].isin(unique_cells["lat"]) &
                    pts["lon"].isin(unique_cells["lon"])
                ]
        return pd.DataFrame(within.drop(columns="geometry", errors="ignore"))

    def count(self, geometry: BaseGeometry, data: pd.DataFrame) -> int:
        subset = self._subset(geometry, data)
        return len(subset)

    def stats(self, geometry: BaseGeometry, data: pd.DataFrame) -> dict[str, Any]:
        subset = self._subset(geometry, data)
        if subset.empty:
            return {"n_obs": 0}

        out: dict[str, Any] = {"n_obs": len(subset)}
        metric_cols = [
            c for c in subset.columns
            if c not in ("lat", "lon", "date", "year", "month")
            and pd.api.types.is_numeric_dtype(subset[c])
        ]
        for col in metric_cols:
            vals = subset[col].dropna()
            if len(vals):
                out[f"{col}_mean"] = float(vals.mean())
                out[f"{col}_std"]  = float(vals.std())
                out[f"{col}_min"]  = float(vals.min())
                out[f"{col}_max"]  = float(vals.max())
        return out


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

_HANDLERS: dict[DatasetKind, Any] = {
    DatasetKind.GBIF:       _GBIFHandler(),
    DatasetKind.MODIS_NDVI: _RasterHandler(nodata_val=-28672),  # MODIS NDVI fill
    DatasetKind.MODIS_LC:   _RasterHandler(nodata_val=255),     # MODIS LC fill
    DatasetKind.GHSL:       _RasterHandler(nodata_val=-200),    # GHSL no-data
    DatasetKind.CAMS:       _CAMSHandler(),
}


def get_handler(kind: DatasetKind | str) -> Any:
    """Return the dataset handler for *kind*."""
    try:
        dk = DatasetKind(kind)
    except ValueError as exc:
        raise UnsupportedDatasetError(
            f"Unknown DatasetKind {kind!r}. "
            f"Valid values: {[k.value for k in DatasetKind]}"
        ) from exc
    return _HANDLERS[dk]


def is_sufficient(
    n_obs: int,
    geometry: BaseGeometry,
    kind: DatasetKind | str,
    thresholds: dict | None = None,
) -> bool:
    """
    Return True when the observation count meets the sufficiency threshold
    for the given dataset kind.

    For raster datasets, a coverage-based check is also applied: if the
    geometry area can be estimated, require min_coverage_pct.
    """
    dk = DatasetKind(kind)
    thresh = (thresholds or {}).get(dk, DEFAULT_THRESHOLDS[dk])

    if dk in (DatasetKind.GBIF, DatasetKind.CAMS):
        return n_obs >= thresh["min_obs"]

    # Raster datasets: pixel count AND coverage
    min_px  = thresh["min_valid_pixels"]
    min_cov = thresh.get("min_coverage_pct", 0.0)

    if n_obs < min_px:
        return False

    # Approximate coverage check using geometry area vs expected pixel count
    if min_cov > 0 and not geometry.is_empty:
        _PIXEL_AREA_KM2 = {
            DatasetKind.MODIS_NDVI: 1.0,    # 1 km²
            DatasetKind.MODIS_LC:   0.25,   # 500 m²
            DatasetKind.GHSL:       0.01,   # 100 m²
        }
        pixel_area = _PIXEL_AREA_KM2.get(dk, 1.0)
        # Very rough area estimate in km² (1° ≈ 111 km)
        bounds = geometry.bounds
        width_km  = (bounds[2] - bounds[0]) * 111.0
        height_km = (bounds[3] - bounds[1]) * 111.0
        area_km2  = width_km * height_km
        expected_pixels = max(area_km2 / pixel_area, 1)
        if n_obs / expected_pixels < min_cov:
            return False

    return True
