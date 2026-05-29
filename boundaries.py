"""
biodiv_mapper.boundaries
------------------------
Downloads, caches, and queries Natural Earth reference boundaries:

  Layer           Resolution  Used for
  ─────────────── ─────────── ──────────────────────────────────────
  Countries       110 m       Country-level fallback; ISO-3 lookup
  Admin-1         10 m        State / province level
  Populated places 10 m       City-level lookup (pop ≥ threshold)

All files are downloaded once to *cache_dir* and reused on subsequent
calls.  No API key required.
"""

from __future__ import annotations

import io
import logging
import zipfile
from pathlib import Path
from typing import Optional

import geopandas as gpd
import requests
from shapely.geometry import Point

from .exceptions import BoundaryDownloadError, LocationNotFoundError

log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Natural Earth download URLs
# ---------------------------------------------------------------------------
_NE_BASE = "https://naturalearth.s3.amazonaws.com"

_URLS: dict[str, str] = {
    "countries":  f"{_NE_BASE}/110m_cultural/ne_110m_admin_0_countries.zip",
    "admin1":     f"{_NE_BASE}/10m_cultural/ne_10m_admin_1_states_provinces.zip",
    "cities":     f"{_NE_BASE}/10m_cultural/ne_10m_populated_places_simple.zip",
}

# Column name used as the primary name field in each layer
_NAME_COL: dict[str, str] = {
    "countries": "NAME",
    "admin1":    "name",
    "cities":    "name",
}

# Column to use as the unique ID per layer
_ID_COL: dict[str, str] = {
    "countries": "ADM0_A3",   # ISO-3 country code
    "admin1":    "adm1_code",
    "cities":    "name",
}

# Default minimum population to include in the city layer
_DEFAULT_MIN_CITY_POP = 100_000


class BoundaryManager:
    """
    Manages Natural Earth reference boundary files.

    Parameters
    ----------
    cache_dir       : Directory where downloaded files are cached.
                      Created if it does not exist.
    min_city_pop    : Minimum city population to include.
    timeout         : HTTP request timeout in seconds.
    """

    def __init__(
        self,
        cache_dir: str | Path = "~/.biodiv_mapper/boundaries",
        min_city_pop: int = _DEFAULT_MIN_CITY_POP,
        timeout: int = 60,
    ) -> None:
        self.cache_dir   = Path(cache_dir).expanduser().resolve()
        self.min_city_pop = min_city_pop
        self.timeout     = timeout
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Lazy-loaded GeoDataFrames
        self._layers: dict[str, gpd.GeoDataFrame] = {}

    # ------------------------------------------------------------------ #
    # Public interface
    # ------------------------------------------------------------------ #

    def countries(self) -> gpd.GeoDataFrame:
        """Return country polygons GeoDataFrame (WGS-84, EPSG:4326)."""
        return self._load("countries")

    def admin1(self) -> gpd.GeoDataFrame:
        """Return admin-1 (state/province) polygons GeoDataFrame."""
        return self._load("admin1")

    def cities(self) -> gpd.GeoDataFrame:
        """Return populated places GeoDataFrame filtered by min_city_pop."""
        gdf = self._load("cities")
        if "pop_max" in gdf.columns:
            return gdf[gdf["pop_max"] >= self.min_city_pop].reset_index(drop=True)
        return gdf

    def country_at(self, lat: float, lng: float) -> Optional[gpd.GeoSeries]:
        """Return the country polygon row that contains (lat, lng), or None."""
        return self._point_in_layer("countries", lat, lng)

    def admin1_at(self, lat: float, lng: float) -> Optional[gpd.GeoSeries]:
        """Return the admin-1 polygon row that contains (lat, lng), or None."""
        return self._point_in_layer("admin1", lat, lng)

    def nearest_city(
        self, lat: float, lng: float, max_dist_deg: float = 1.0
    ) -> Optional[gpd.GeoSeries]:
        """
        Return the nearest populated place within *max_dist_deg* degrees, or None.
        Uses Euclidean distance in geographic coordinates (sufficient for this
        use-case; for high-accuracy work reproject to an equal-area CRS first).
        """
        cities = self.cities()
        if cities.empty:
            return None
        pt = Point(lng, lat)
        dists = cities.geometry.distance(pt)
        nearest_idx = dists.idxmin()
        if dists[nearest_idx] > max_dist_deg:
            return None
        return cities.loc[nearest_idx]

    def lookup_name(self, name: str) -> tuple[float, float]:
        """
        Resolve a place name to (lat, lng) using the cached boundary layers.
        Searches countries → admin-1 → cities in that order.
        Raises LocationNotFoundError if not found.
        """
        name_lower = name.strip().lower()

        for layer_name, gdf in [
            ("countries", self.countries()),
            ("admin1",    self.admin1()),
            ("cities",    self.cities()),
        ]:
            nc = _NAME_COL[layer_name]
            if nc not in gdf.columns:
                continue
            mask = gdf[nc].str.lower().str.strip() == name_lower
            if mask.any():
                row  = gdf[mask].iloc[0]
                cent = row.geometry.centroid
                log.debug("Resolved %r → %s centroid (%.4f, %.4f)", name, layer_name, cent.y, cent.x)
                return float(cent.y), float(cent.x)

        # Fuzzy fallback: substring match
        for layer_name, gdf in [
            ("countries", self.countries()),
            ("cities",    self.cities()),
        ]:
            nc = _NAME_COL[layer_name]
            if nc not in gdf.columns:
                continue
            mask = gdf[nc].str.lower().str.contains(name_lower, na=False)
            if mask.any():
                row  = gdf[mask].iloc[0]
                cent = row.geometry.centroid
                log.debug("Fuzzy-resolved %r → %r (%.4f, %.4f)", name, row[nc], cent.y, cent.x)
                return float(cent.y), float(cent.x)

        raise LocationNotFoundError(
            f"Could not resolve {name!r} to a location. "
            "Check spelling or pass coordinates (lat, lng) directly."
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _load(self, layer: str) -> gpd.GeoDataFrame:
        if layer not in self._layers:
            self._layers[layer] = self._read_or_download(layer)
        return self._layers[layer]

    def _point_in_layer(
        self, layer: str, lat: float, lng: float
    ) -> Optional[gpd.GeoSeries]:
        gdf = self._load(layer)
        pt  = Point(lng, lat)
        # Use spatial index for speed
        candidates = gdf[gdf.geometry.intersects(pt.buffer(0))]
        if candidates.empty:
            # Nearest fallback
            dists = gdf.geometry.distance(pt)
            idx = dists.idxmin()
            if dists[idx] < 0.5:          # within 0.5° tolerance
                return gdf.loc[idx]
            return None
        return candidates.iloc[0]

    def _read_or_download(self, layer: str) -> gpd.GeoDataFrame:
        gpkg_path = self.cache_dir / f"ne_{layer}.gpkg"
        if gpkg_path.exists():
            log.debug("Loading cached boundary: %s", gpkg_path)
            gdf = gpd.read_file(gpkg_path)
            return gdf.to_crs("EPSG:4326")

        url = _URLS[layer]
        log.info("Downloading %s boundary from %s …", layer, url)
        try:
            resp = requests.get(url, timeout=self.timeout)
            resp.raise_for_status()
        except requests.RequestException as exc:
            raise BoundaryDownloadError(
                f"Failed to download {layer} boundary from {url}: {exc}"
            ) from exc

        try:
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                shp_names = [n for n in zf.namelist() if n.endswith(".shp")]
                if not shp_names:
                    raise BoundaryDownloadError(
                        f"No .shp file found in archive from {url}"
                    )
                # Extract to a temp sub-directory, read, re-save as GeoPackage
                tmp_dir = self.cache_dir / f"_tmp_{layer}"
                tmp_dir.mkdir(exist_ok=True)
                zf.extractall(tmp_dir)
                shp_path = tmp_dir / shp_names[0]
                gdf = gpd.read_file(shp_path).to_crs("EPSG:4326")
        except (zipfile.BadZipFile, Exception) as exc:
            raise BoundaryDownloadError(
                f"Could not parse downloaded archive for {layer}: {exc}"
            ) from exc

        # Cache as GeoPackage for fast future reads
        gdf.to_file(gpkg_path, driver="GPKG", layer=layer)
        log.info("Cached %s boundary → %s", layer, gpkg_path)

        # Clean up temp extraction directory
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

        return gdf
