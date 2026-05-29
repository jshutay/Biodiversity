"""
biodiv_mapper.result
--------------------
Data structures returned by LocationResolver.resolve().
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from shapely.geometry.base import BaseGeometry


class ResolutionLevel(str, Enum):
    """
    Ordered resolution hierarchy, finest → coarsest.

    H3 approximate areas (equal-area hexagonal cells):
        H3_R7  ~5 km²      suitable for GHSL 100 m, MODIS 500 m
        H3_R6  ~36 km²     suitable for MODIS 1 km NDVI
        H3_R5  ~252 km²    intermediate
        H3_R4  ~1 770 km²  coarse; closest to CAMS ~80 km pixel
    Non-H3 levels use Natural Earth polygon boundaries.
    """

    H3_R7  = "h3_r7"
    H3_R6  = "h3_r6"
    H3_R5  = "h3_r5"
    H3_R4  = "h3_r4"
    CITY   = "city"
    ADMIN1 = "admin1"
    COUNTRY = "country"

    # Convenience: numeric H3 resolution from enum member
    @property
    def h3_res(self) -> int | None:
        _map = {
            ResolutionLevel.H3_R7: 7,
            ResolutionLevel.H3_R6: 6,
            ResolutionLevel.H3_R5: 5,
            ResolutionLevel.H3_R4: 4,
        }
        return _map.get(self)

    @property
    def is_h3(self) -> bool:
        return self.h3_res is not None


# Ordered list used by the resolver for iteration
RESOLUTION_ORDER: list[ResolutionLevel] = [
    ResolutionLevel.H3_R7,
    ResolutionLevel.H3_R6,
    ResolutionLevel.H3_R5,
    ResolutionLevel.H3_R4,
    ResolutionLevel.CITY,
    ResolutionLevel.ADMIN1,
    ResolutionLevel.COUNTRY,
]


@dataclass
class MappingResult:
    """
    Returned by LocationResolver.resolve().

    Attributes
    ----------
    level           : Resolution level at which sufficient data was found.
    unit_id         : Unique identifier for the spatial unit.
                      H3 cell ID (str), Natural Earth 'name' field, or
                      ISO-3 country code.
    unit_name       : Human-readable place name.
    geometry        : Shapely geometry of the spatial unit (WGS-84).
    n_obs           : Number of observations/valid pixels in the unit
                      at the resolved level.
    stats           : Dataset-specific summary statistics dict.
                      Keys vary by dataset (see datasets.py).
    fallback_used   : True when the resolver stepped coarser than the
                      start level to find sufficient data.
    fallback_reason : Human-readable explanation of why fallback occurred.
    dataset_kind    : The DatasetKind that was evaluated (str).
    location_input  : Original location argument passed to resolve().
    """

    level           : ResolutionLevel
    unit_id         : str
    unit_name       : str
    geometry        : BaseGeometry
    n_obs           : int
    stats           : dict[str, Any] = field(default_factory=dict)
    fallback_used   : bool = False
    fallback_reason : str = ""
    dataset_kind    : str = ""
    location_input  : Any = None

    def __repr__(self) -> str:  # noqa: D105
        fb = f"  ⚠ fallback: {self.fallback_reason}" if self.fallback_used else ""
        return (
            f"MappingResult("
            f"level={self.level.value!r}, "
            f"unit={self.unit_name!r}, "
            f"n_obs={self.n_obs}, "
            f"dataset={self.dataset_kind!r}"
            f"{fb})"
        )
