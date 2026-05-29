"""
biodiv_mapper.exceptions
------------------------
Custom exception hierarchy for the biodiv-mapper package.
"""


class BiodivMapperError(Exception):
    """Base class for all biodiv-mapper errors."""


class LocationNotFoundError(BiodivMapperError):
    """Raised when a named location cannot be geocoded or matched to a boundary."""


class BoundaryDownloadError(BiodivMapperError):
    """Raised when a Natural Earth boundary file cannot be downloaded or parsed."""


class InsufficientDataError(BiodivMapperError):
    """
    Raised when no resolution level — including the coarsest fallback — has
    enough observations for a dataset.  In practice the resolver always returns
    the country level regardless, so this is only raised if the caller passes
    raise_on_empty=True.
    """


class UnsupportedDatasetError(BiodivMapperError):
    """Raised when an unrecognised DatasetKind string is passed."""


class RasterReadError(BiodivMapperError):
    """Raised when a raster file cannot be opened or zonal-stats cannot be computed."""
