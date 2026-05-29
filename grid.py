"""
biodiv_mapper.grid
------------------
H3 hexagonal grid utilities.

Supports both h3 3.x and 4.x APIs via a thin compatibility shim.
h3 4.x  (released 2024): latlng_to_cell / cell_to_boundary / cell_to_latlng
h3 3.x  (legacy):        geo_to_h3      / h3_to_geo_boundary / h3_to_geo
"""

from __future__ import annotations

import importlib
from typing import Sequence

import numpy as np
from shapely.geometry import Polygon, mapping, shape

# ---------------------------------------------------------------------------
# h3 version compatibility shim
# ---------------------------------------------------------------------------
_h3 = importlib.import_module("h3")
_H3_VERSION_MAJOR = int(getattr(_h3, "__version__", "3.0.0").split(".")[0])


def _latlng_to_cell(lat: float, lng: float, res: int) -> str:
    if _H3_VERSION_MAJOR >= 4:
        return _h3.latlng_to_cell(lat, lng, res)
    return _h3.geo_to_h3(lat, lng, res)


def _cell_to_boundary(cell: str) -> list[tuple[float, float]]:
    """Return boundary as list of (lat, lon) pairs."""
    if _H3_VERSION_MAJOR >= 4:
        return _h3.cell_to_boundary(cell)          # returns [(lat,lng), ...]
    return _h3.h3_to_geo_boundary(cell)            # same format


def _cell_to_latlng(cell: str) -> tuple[float, float]:
    """Return centroid as (lat, lon)."""
    if _H3_VERSION_MAJOR >= 4:
        return _h3.cell_to_latlng(cell)
    return _h3.h3_to_geo(cell)


def _k_ring(cell: str, k: int) -> set[str]:
    if _H3_VERSION_MAJOR >= 4:
        return _h3.grid_disk(cell, k)
    return _h3.k_ring(cell, k)


def _compact_cells(cells: Sequence[str]) -> set[str]:
    if _H3_VERSION_MAJOR >= 4:
        return set(_h3.compact_cells(cells))
    return set(_h3.compact(cells))


# ---------------------------------------------------------------------------
# Public helpers
# ---------------------------------------------------------------------------

def point_to_cell(lat: float, lng: float, resolution: int) -> str:
    """
    Return the H3 cell ID containing (lat, lng) at the given resolution.

    Parameters
    ----------
    lat        : WGS-84 latitude  (−90 … +90)
    lng        : WGS-84 longitude (−180 … +180)
    resolution : H3 resolution (0–15; use 4–7 for this project)
    """
    return _latlng_to_cell(lat, lng, resolution)


def cell_to_polygon(cell: str) -> Polygon:
    """
    Return a Shapely Polygon (WGS-84) for the given H3 cell.
    H3 boundary vertices are (lat, lng); we flip to (lng, lat) for Shapely.
    """
    boundary = _cell_to_boundary(cell)                  # [(lat, lng), ...]
    coords   = [(lng, lat) for lat, lng in boundary]    # → [(lng, lat), ...]
    return Polygon(coords)


def cell_centroid(cell: str) -> tuple[float, float]:
    """Return (lat, lng) centroid of an H3 cell."""
    return _cell_to_latlng(cell)


def polygon_to_cells(polygon: Polygon, resolution: int) -> list[str]:
    """
    Return all H3 cells at *resolution* that intersect *polygon*.
    Uses h3.polyfill / h3.polygon_to_cells depending on version.
    """
    # Build geo_json_conformant dict (lng first, lat second)
    coords = list(polygon.exterior.coords)
    geo    = {"type": "Polygon", "coordinates": [[(lng, lat) for lng, lat in coords]]}

    if _H3_VERSION_MAJOR >= 4:
        h3_polygon = _h3.LatLngPoly(
            [(lat, lng) for lng, lat in coords]
        )
        return list(_h3.polygon_to_cells(h3_polygon, resolution))
    # h3 3.x
    return list(_h3.polyfill_geojson(geo, resolution))


def approx_area_km2(resolution: int) -> float:
    """
    Return the *approximate* average area (km²) of an H3 cell at
    the given resolution.  These are averages; actual cell area varies
    by latitude.

    Source: h3geo.org/docs/core-library/restable
    """
    _AREAS = {
        0:  4_250_546.8,
        1:    607_220.9,
        2:     86_745.9,
        3:     12_392.3,
        4:      1_770.3,
        5:        252.9,
        6:         36.1,
        7:          5.2,
        8:          0.7,
        9:          0.1,
    }
    return _AREAS.get(resolution, float("nan"))
