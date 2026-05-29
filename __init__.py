"""
biodiv_mapper
=============
Hierarchical spatial resolution mapper for GBIF, MODIS, GHSL, and CAMS
biodiversity datasets.

Resolves any location (coordinate, city name, or country name) to the
finest spatial unit that has sufficient observations for a given dataset,
falling back through:

  H3_R7 → H3_R6 → H3_R5 → H3_R4 → city → admin1 → country

Quick start
-----------
    from biodiv_mapper import LocationResolver, DatasetKind

    resolver = LocationResolver()          # downloads Natural Earth on first run

    # Single dataset
    result = resolver.resolve(
        location=(51.5074, -0.1278),       # London
        kind=DatasetKind.GBIF,
        data=gbif_gdf,                     # GeoDataFrame with Point geometry
    )
    print(result)
    # MappingResult(level='h3_r6', unit='H3:86194ad4fffffff', n_obs=143, dataset='gbif')

    # All datasets at once
    results = resolver.resolve_all(
        location="Nairobi",
        datasets={
            DatasetKind.GBIF:       gbif_gdf,
            DatasetKind.MODIS_NDVI: "/data/ndvi_2020.tif",
            DatasetKind.GHSL:       "/data/ghsl_2020.tif",
            DatasetKind.CAMS:       cams_df,
        },
    )
    display(resolver.summary(results))    # tidy DataFrame — works in Databricks

Configuring thresholds
-----------------------
    from biodiv_mapper import LocationResolver, DatasetKind

    resolver = LocationResolver(
        thresholds={
            DatasetKind.GBIF: {"min_obs": 25},
            DatasetKind.CAMS: {"min_obs": 12},
        }
    )
"""

from .datasets   import DatasetKind
from .exceptions import (
    BiodivMapperError,
    BoundaryDownloadError,
    InsufficientDataError,
    LocationNotFoundError,
    RasterReadError,
    UnsupportedDatasetError,
)
from .grid     import approx_area_km2, cell_to_polygon, point_to_cell
from .resolver import LocationResolver
from .result   import MappingResult, ResolutionLevel, RESOLUTION_ORDER

__all__ = [
    # Core public API
    "LocationResolver",
    "DatasetKind",
    "MappingResult",
    "ResolutionLevel",
    "RESOLUTION_ORDER",
    # Grid utilities
    "point_to_cell",
    "cell_to_polygon",
    "approx_area_km2",
    # Exceptions
    "BiodivMapperError",
    "BoundaryDownloadError",
    "InsufficientDataError",
    "LocationNotFoundError",
    "RasterReadError",
    "UnsupportedDatasetError",
]

__version__ = "0.1.0"
