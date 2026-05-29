"""
biodiv_mapper.resolver
-----------------------
LocationResolver — the main public entry point.

Resolves a location to the finest spatial unit that has sufficient
observations for a given dataset, falling back through:

  H3_R7 → H3_R6 → H3_R5 → H3_R4 → city → admin1 → country

Usage
-----
    from biodiv_mapper import LocationResolver, DatasetKind

    resolver = LocationResolver()

    # By coordinate
    result = resolver.resolve(
        location=(51.5074, -0.1278),   # London
        kind=DatasetKind.GBIF,
        data=gbif_gdf,
    )

    # By name
    result = resolver.resolve(
        location="Nairobi",
        kind=DatasetKind.GHSL,
        data="/path/to/ghsl_2020.tif",
    )

    # All datasets in one call
    results = resolver.resolve_all(
        location=(51.5074, -0.1278),
        datasets={
            DatasetKind.GBIF:       gbif_gdf,
            DatasetKind.MODIS_NDVI: "/path/to/ndvi.tif",
            DatasetKind.GHSL:       "/path/to/ghsl.tif",
            DatasetKind.CAMS:       cams_df,
        }
    )
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Union

import geopandas as gpd
import pandas as pd
from shapely.geometry import Point

from .boundaries import BoundaryManager
from .datasets  import (
    DatasetKind,
    DATASET_START_LEVEL,
    DEFAULT_THRESHOLDS,
    get_handler,
    is_sufficient,
)
from .exceptions import LocationNotFoundError
from .grid import cell_to_polygon, cell_centroid, point_to_cell
from .result import MappingResult, ResolutionLevel, RESOLUTION_ORDER

log = logging.getLogger(__name__)

# Input types accepted by resolve()
LocationInput = Union[
    tuple,               # (lat, lng)
    list,                # [lat, lng]
    str,                 # place name
    gpd.GeoSeries,       # single-row GeoSeries with geometry
]


class LocationResolver:
    """
    Resolves a location to the finest spatial unit that has sufficient
    observations for a given dataset.

    Parameters
    ----------
    cache_dir       : Directory for cached Natural Earth boundary files.
    thresholds      : Override default sufficiency thresholds per dataset.
                      Dict mapping DatasetKind → {"min_obs": int, …}.
    min_city_pop    : Minimum city population for the city boundary layer.
    max_city_dist_deg: Maximum distance (degrees) to snap a point to a city.
    raise_on_empty  : Raise InsufficientDataError if even the country level
                      has no data.  Default False (return country anyway).
    """

    def __init__(
        self,
        cache_dir: str | Path = "~/.biodiv_mapper/boundaries",
        thresholds: dict | None = None,
        min_city_pop: int = 100_000,
        max_city_dist_deg: float = 1.0,
        raise_on_empty: bool = False,
    ) -> None:
        self._bm = BoundaryManager(
            cache_dir=cache_dir,
            min_city_pop=min_city_pop,
        )
        self._thresholds       = thresholds
        self._max_city_dist    = max_city_dist_deg
        self._raise_on_empty   = raise_on_empty

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def resolve(
        self,
        location: LocationInput,
        kind: DatasetKind | str,
        data: Any,
    ) -> MappingResult:
        """
        Resolve *location* to the finest spatial unit with sufficient *data*
        for dataset *kind*.

        Parameters
        ----------
        location : (lat, lng) tuple / list, place-name str, or GeoSeries.
        kind     : DatasetKind (or its string value).
        data     : Dataset-specific input:
                     GBIF        → GeoDataFrame with Point geometry (WGS-84)
                     MODIS_NDVI  → str/Path to GeoTIFF (or list thereof)
                     MODIS_LC    → str/Path to GeoTIFF (or list thereof)
                     GHSL        → str/Path to GeoTIFF (or list thereof)
                     CAMS        → pandas DataFrame with lat, lon, date cols

        Returns
        -------
        MappingResult with .level, .unit_id, .unit_name, .geometry, .n_obs,
        .stats, .fallback_used, .fallback_reason.
        """
        dk      = DatasetKind(kind)
        lat, lng = self._parse_location(location)
        handler = get_handler(dk)
        start   = DATASET_START_LEVEL[dk]

        # Build the resolution levels to try, starting from dataset start level
        start_idx = RESOLUTION_ORDER.index(start)
        levels_to_try = RESOLUTION_ORDER[start_idx:]

        first_level  = levels_to_try[0]
        fallback_used  = False
        fallback_reason = ""

        for level in levels_to_try:
            geom, uid, uname = self._geometry_for_level(lat, lng, level)
            if geom is None:
                log.debug("No geometry for %s at %s — skipping", level, (lat, lng))
                continue

            n_obs = handler.count(geom, data)
            sufficient = is_sufficient(n_obs, geom, dk, self._thresholds)

            if sufficient:
                if level != first_level:
                    fallback_used   = True
                    fallback_reason = (
                        f"Fell back from {first_level.value} to {level.value}: "
                        f"only {n_obs} obs at {first_level.value} "
                        f"(threshold: {self._threshold_str(dk)})"
                    )
                stats = handler.stats(geom, data)
                log.info(
                    "Resolved %s to %s / %r  (n_obs=%d, fallback=%s)",
                    location, level.value, uname, n_obs, fallback_used,
                )
                return MappingResult(
                    level           = level,
                    unit_id         = uid,
                    unit_name       = uname,
                    geometry        = geom,
                    n_obs           = n_obs,
                    stats           = stats,
                    fallback_used   = fallback_used,
                    fallback_reason = fallback_reason,
                    dataset_kind    = dk.value,
                    location_input  = location,
                )

        # --- Final fallback: return country regardless ---
        geom, uid, uname = self._geometry_for_level(lat, lng, ResolutionLevel.COUNTRY)
        n_obs = handler.count(geom, data) if geom is not None else 0
        stats = handler.stats(geom, data) if geom is not None else {}

        log.warning(
            "No sufficient data found for %s at any level; returning country %r",
            dk.value, uname,
        )
        return MappingResult(
            level           = ResolutionLevel.COUNTRY,
            unit_id         = uid or "UNKNOWN",
            unit_name       = uname or "Unknown",
            geometry        = geom,
            n_obs           = n_obs,
            stats           = stats,
            fallback_used   = True,
            fallback_reason = f"No level had sufficient data; forced country fallback.",
            dataset_kind    = dk.value,
            location_input  = location,
        )

    def resolve_all(
        self,
        location: LocationInput,
        datasets: dict[DatasetKind | str, Any],
    ) -> dict[str, MappingResult]:
        """
        Resolve *location* for every dataset in *datasets*.

        Parameters
        ----------
        location : Same as resolve().
        datasets : Mapping of DatasetKind → data.

        Returns
        -------
        Dict mapping DatasetKind.value (str) → MappingResult.
        """
        results: dict[str, MappingResult] = {}
        for kind, data in datasets.items():
            dk = DatasetKind(kind)
            results[dk.value] = self.resolve(location, dk, data)
        return results

    def summary(self, results: dict[str, MappingResult]) -> pd.DataFrame:
        """
        Return a tidy DataFrame summarising a resolve_all() result dict.

        Useful for quick inspection in a Databricks notebook:
            display(resolver.summary(results))
        """
        rows = []
        for dk_val, r in results.items():
            rows.append({
                "dataset"       : dk_val,
                "level"         : r.level.value,
                "unit_name"     : r.unit_name,
                "unit_id"       : r.unit_id,
                "n_obs"         : r.n_obs,
                "fallback_used" : r.fallback_used,
                "fallback_reason": r.fallback_reason,
            })
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _parse_location(self, location: LocationInput) -> tuple[float, float]:
        """Return (lat, lng) from any supported input type."""
        if isinstance(location, (tuple, list)) and len(location) >= 2:
            return float(location[0]), float(location[1])

        if isinstance(location, str):
            return self._bm.lookup_name(location)

        if isinstance(location, gpd.GeoSeries):
            pt = location.geometry if hasattr(location, "geometry") else location
            cent = pt.centroid if hasattr(pt, "centroid") else pt
            return float(cent.y), float(cent.x)

        if hasattr(location, "__geo_interface__"):
            from shapely.geometry import shape
            geom = shape(location.__geo_interface__)
            cent = geom.centroid
            return float(cent.y), float(cent.x)

        raise LocationNotFoundError(
            f"Unsupported location type: {type(location).__name__}. "
            "Pass (lat, lng) tuple, a place-name string, or a GeoSeries."
        )

    def _geometry_for_level(
        self, lat: float, lng: float, level: ResolutionLevel
    ) -> tuple[Any, str, str]:
        """
        Return (geometry, unit_id, unit_name) for *level* at (lat, lng).
        Returns (None, '', '') if the level cannot be determined.
        """
        if level.is_h3:
            res  = level.h3_res
            cell = point_to_cell(lat, lng, res)
            geom = cell_to_polygon(cell)
            return geom, cell, f"H3:{cell}"

        if level == ResolutionLevel.CITY:
            row = self._bm.nearest_city(lat, lng, self._max_city_dist)
            if row is None:
                return None, "", ""
            geom = row.geometry if hasattr(row.geometry, "buffer") else row.geometry
            # Cities are points in Natural Earth; buffer by ~0.1° for containment
            geom = geom.buffer(0.1)
            name = str(row.get("name", "Unknown"))
            uid  = name
            return geom, uid, name

        if level == ResolutionLevel.ADMIN1:
            row = self._bm.admin1_at(lat, lng)
            if row is None:
                return None, "", ""
            geom  = row.geometry
            name  = str(row.get("name", "Unknown"))
            uid   = str(row.get("adm1_code", name))
            return geom, uid, name

        if level == ResolutionLevel.COUNTRY:
            row = self._bm.country_at(lat, lng)
            if row is None:
                # Last-resort: find nearest country centroid
                countries = self._bm.countries()
                pt = Point(lng, lat)
                dists = countries.geometry.distance(pt)
                row   = countries.loc[dists.idxmin()]
            geom  = row.geometry
            name  = str(row.get("NAME",     row.get("name", "Unknown")))
            uid   = str(row.get("ADM0_A3",  row.get("ISO_A3", name)))
            return geom, uid, name

        return None, "", ""

    def _threshold_str(self, dk: DatasetKind) -> str:
        t = (self._thresholds or {}).get(dk, DEFAULT_THRESHOLDS[dk])
        return str(t)
