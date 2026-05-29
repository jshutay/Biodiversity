"""
tests/test_biodiv_mapper.py
---------------------------
Unit and integration tests for biodiv-mapper.
Run with: pytest tests/ -v
"""

import io
import math
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import Point, Polygon, box

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def london_latlon():
    return (51.5074, -0.1278)


@pytest.fixture
def nairobi_latlon():
    return (-1.2921, 36.8219)


@pytest.fixture
def tiny_gbif_gdf():
    """Small GBIF-style GeoDataFrame centred near London."""
    lats = [51.50, 51.51, 51.52, 51.48, 51.49,
            51.53, 51.47, 51.50, 51.51, 51.52, 51.50, 51.49]
    lons = [-0.12, -0.13, -0.11, -0.14, -0.10,
            -0.12, -0.13, -0.11, -0.14, -0.10, -0.15, -0.09]
    species = ["Parus major", "Turdus merula", "Parus major",
               "Erithacus rubecula", "Turdus merula", "Parus major",
               "Columba palumbus", "Erithacus rubecula", "Columba palumbus",
               "Parus major", "Turdus merula", "Erithacus rubecula"]
    df = pd.DataFrame({
        "species"  : species,
        "year"     : [2018] * 6 + [2019] * 6,
        "taxonRank": ["SPECIES"] * 12,
    })
    return gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(lons, lats),
        crs="EPSG:4326",
    )


@pytest.fixture
def empty_gbif_gdf():
    return gpd.GeoDataFrame(
        columns=["species", "year", "geometry"],
        geometry="geometry",
    ).set_crs("EPSG:4326")


@pytest.fixture
def cams_df_london():
    """Minimal CAMS-style DataFrame covering the London area."""
    rows = []
    for month in range(1, 13):
        rows.append({
            "lat": 51.5, "lon": -0.12,
            "date": f"2020-{month:02d}-01",
            "no2_ugm3": 30.0 + month,
            "pm25_ugm3": 12.0 + month * 0.5,
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# grid.py
# ---------------------------------------------------------------------------

class TestGrid:

    def test_point_to_cell_returns_string(self, london_latlon):
        from biodiv_mapper.grid import point_to_cell
        cell = point_to_cell(*london_latlon, resolution=6)
        assert isinstance(cell, str)
        assert len(cell) > 0

    def test_cell_to_polygon_returns_polygon(self, london_latlon):
        from biodiv_mapper.grid import point_to_cell, cell_to_polygon
        cell = point_to_cell(*london_latlon, resolution=6)
        poly = cell_to_polygon(cell)
        assert poly.is_valid
        assert not poly.is_empty
        assert poly.geom_type == "Polygon"

    def test_polygon_contains_input_point(self, london_latlon):
        from biodiv_mapper.grid import point_to_cell, cell_to_polygon
        lat, lng = london_latlon
        cell = point_to_cell(lat, lng, resolution=7)
        poly = cell_to_polygon(cell)
        assert poly.contains(Point(lng, lat))

    def test_same_cell_at_same_resolution(self, london_latlon):
        from biodiv_mapper.grid import point_to_cell
        c1 = point_to_cell(*london_latlon, resolution=5)
        c2 = point_to_cell(*london_latlon, resolution=5)
        assert c1 == c2

    def test_different_cells_at_different_resolutions(self, london_latlon):
        from biodiv_mapper.grid import point_to_cell
        c4 = point_to_cell(*london_latlon, resolution=4)
        c7 = point_to_cell(*london_latlon, resolution=7)
        assert c4 != c7

    def test_approx_area_decreases_with_resolution(self):
        from biodiv_mapper.grid import approx_area_km2
        for res in range(4, 8):
            assert approx_area_km2(res) > approx_area_km2(res + 1)

    def test_approx_area_r6_is_reasonable(self):
        from biodiv_mapper.grid import approx_area_km2
        # H3 R6 should be ~36 km²
        assert 20 < approx_area_km2(6) < 60


# ---------------------------------------------------------------------------
# result.py
# ---------------------------------------------------------------------------

class TestResolutionLevel:

    def test_h3_levels_have_h3_res(self):
        from biodiv_mapper.result import ResolutionLevel
        assert ResolutionLevel.H3_R6.h3_res == 6
        assert ResolutionLevel.H3_R7.h3_res == 7
        assert ResolutionLevel.H3_R4.h3_res == 4

    def test_non_h3_levels_return_none(self):
        from biodiv_mapper.result import ResolutionLevel
        assert ResolutionLevel.CITY.h3_res    is None
        assert ResolutionLevel.COUNTRY.h3_res is None

    def test_is_h3_flag(self):
        from biodiv_mapper.result import ResolutionLevel
        assert ResolutionLevel.H3_R5.is_h3   is True
        assert ResolutionLevel.ADMIN1.is_h3  is False

    def test_resolution_order_length(self):
        from biodiv_mapper.result import RESOLUTION_ORDER, ResolutionLevel
        assert len(RESOLUTION_ORDER) == len(ResolutionLevel)

    def test_resolution_order_starts_fine(self):
        from biodiv_mapper.result import RESOLUTION_ORDER, ResolutionLevel
        assert RESOLUTION_ORDER[0] == ResolutionLevel.H3_R7
        assert RESOLUTION_ORDER[-1] == ResolutionLevel.COUNTRY


class TestMappingResult:

    def test_repr_no_fallback(self, london_latlon):
        from biodiv_mapper.result import MappingResult, ResolutionLevel
        r = MappingResult(
            level=ResolutionLevel.H3_R6,
            unit_id="abc123",
            unit_name="H3:abc123",
            geometry=box(-0.2, 51.4, -0.1, 51.6),
            n_obs=42,
            dataset_kind="gbif",
        )
        assert "h3_r6" in repr(r)
        assert "fallback" not in repr(r)

    def test_repr_with_fallback(self):
        from biodiv_mapper.result import MappingResult, ResolutionLevel
        r = MappingResult(
            level=ResolutionLevel.COUNTRY,
            unit_id="GBR",
            unit_name="United Kingdom",
            geometry=box(-5, 50, 2, 58),
            n_obs=5,
            fallback_used=True,
            fallback_reason="Fell back from h3_r7 to country",
            dataset_kind="gbif",
        )
        assert "fallback" in repr(r)


# ---------------------------------------------------------------------------
# datasets.py
# ---------------------------------------------------------------------------

class TestGBIFHandler:

    def test_count_within_geometry(self, tiny_gbif_gdf):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.GBIF)
        geom = box(-0.20, 51.45, -0.05, 51.55)
        n = handler.count(geom, tiny_gbif_gdf)
        assert n > 0

    def test_count_empty_geodataframe(self, empty_gbif_gdf):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.GBIF)
        geom = box(-0.20, 51.45, -0.05, 51.55)
        assert handler.count(geom, empty_gbif_gdf) == 0

    def test_count_outside_geometry(self, tiny_gbif_gdf):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.GBIF)
        # Bounding box far from London
        geom = box(10.0, 48.0, 11.0, 49.0)
        assert handler.count(geom, tiny_gbif_gdf) == 0

    def test_stats_includes_species(self, tiny_gbif_gdf):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.GBIF)
        geom = box(-0.20, 51.45, -0.05, 51.55)
        stats = handler.stats(geom, tiny_gbif_gdf)
        assert "n_species"   in stats
        assert "n_records"   in stats
        assert stats["n_species"] >= 1

    def test_stats_empty_returns_zero(self, empty_gbif_gdf):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.GBIF)
        geom = box(-1, -1, 1, 1)
        stats = handler.stats(geom, empty_gbif_gdf)
        assert stats["n_records"] == 0


class TestCAMSHandler:

    def test_count_nearby(self, cams_df_london):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.CAMS)
        geom = box(-0.5, 51.2, 0.2, 51.8)
        n = handler.count(geom, cams_df_london)
        assert n == 12   # 12 monthly rows

    def test_count_far_away(self, cams_df_london):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.CAMS)
        geom = box(10.0, 48.0, 11.0, 49.0)
        n = handler.count(geom, cams_df_london)
        assert n == 0

    def test_stats_includes_no2(self, cams_df_london):
        from biodiv_mapper.datasets import get_handler, DatasetKind
        handler = get_handler(DatasetKind.CAMS)
        geom = box(-0.5, 51.2, 0.2, 51.8)
        stats = handler.stats(geom, cams_df_london)
        assert "no2_ugm3_mean"  in stats
        assert "pm25_ugm3_mean" in stats
        assert stats["no2_ugm3_mean"] > 0


class TestIsSufficient:

    def test_gbif_sufficient(self):
        from biodiv_mapper.datasets import is_sufficient, DatasetKind
        geom = box(-1, -1, 1, 1)
        assert is_sufficient(15, geom, DatasetKind.GBIF) is True

    def test_gbif_insufficient(self):
        from biodiv_mapper.datasets import is_sufficient, DatasetKind
        geom = box(-1, -1, 1, 1)
        assert is_sufficient(5, geom, DatasetKind.GBIF) is False

    def test_cams_sufficient(self):
        from biodiv_mapper.datasets import is_sufficient, DatasetKind
        geom = box(-1, -1, 1, 1)
        assert is_sufficient(12, geom, DatasetKind.CAMS) is True

    def test_cams_insufficient(self):
        from biodiv_mapper.datasets import is_sufficient, DatasetKind
        geom = box(-1, -1, 1, 1)
        assert is_sufficient(3, geom, DatasetKind.CAMS) is False

    def test_custom_threshold_gbif(self):
        from biodiv_mapper.datasets import is_sufficient, DatasetKind
        geom = box(-1, -1, 1, 1)
        custom = {DatasetKind.GBIF: {"min_obs": 50}}
        assert is_sufficient(15, geom, DatasetKind.GBIF, custom) is False
        assert is_sufficient(55, geom, DatasetKind.GBIF, custom) is True

    def test_unsupported_kind_raises(self):
        from biodiv_mapper.exceptions import UnsupportedDatasetError
        from biodiv_mapper.datasets   import get_handler
        with pytest.raises(UnsupportedDatasetError):
            get_handler("bad_dataset_kind")


# ---------------------------------------------------------------------------
# boundaries.py  (mocked downloads)
# ---------------------------------------------------------------------------

def _make_fake_countries_gdf():
    """Minimal GeoDataFrame that mimics a Natural Earth countries layer."""
    polys = [
        box(-5, 49, 2, 61),    # UK
        box(-10, 35, 4,  44),  # Spain-ish
        box(33, -5, 42, 5),    # Kenya-ish
    ]
    return gpd.GeoDataFrame(
        {
            "NAME":    ["United Kingdom", "Spain", "Kenya"],
            "ADM0_A3": ["GBR",           "ESP",   "KEN"],
        },
        geometry=polys,
        crs="EPSG:4326",
    )


def _make_fake_cities_gdf():
    return gpd.GeoDataFrame(
        {
            "name":    ["London",        "Madrid",        "Nairobi"],
            "pop_max": [8_982_000,       3_305_000,       4_397_000],
        },
        geometry=[Point(-0.1278, 51.5074),
                  Point(-3.7038, 40.4168),
                  Point(36.8219, -1.2921)],
        crs="EPSG:4326",
    )


class TestBoundaryManager:

    @pytest.fixture
    def bm_with_fake_data(self, tmp_path):
        from biodiv_mapper.boundaries import BoundaryManager
        bm = BoundaryManager(cache_dir=tmp_path)
        # Inject fake layers without downloading
        bm._layers["countries"] = _make_fake_countries_gdf()
        bm._layers["admin1"]    = _make_fake_countries_gdf()   # reuse for simplicity
        bm._layers["cities"]    = _make_fake_cities_gdf()
        return bm

    def test_country_at_london(self, bm_with_fake_data):
        row = bm_with_fake_data.country_at(51.5074, -0.1278)
        assert row is not None
        assert row["ADM0_A3"] == "GBR"

    def test_country_at_nairobi(self, bm_with_fake_data):
        row = bm_with_fake_data.country_at(-1.29, 36.82)
        assert row is not None
        assert row["ADM0_A3"] == "KEN"

    def test_nearest_city_london(self, bm_with_fake_data):
        row = bm_with_fake_data.nearest_city(51.5074, -0.1278)
        assert row is not None
        assert row["name"] == "London"

    def test_nearest_city_no_match_if_too_far(self, bm_with_fake_data):
        # Point in middle of Pacific
        row = bm_with_fake_data.nearest_city(0.0, 160.0, max_dist_deg=1.0)
        assert row is None

    def test_lookup_name_exact(self, bm_with_fake_data):
        lat, lng = bm_with_fake_data.lookup_name("Kenya")
        assert isinstance(lat, float)
        assert isinstance(lng, float)

    def test_lookup_name_case_insensitive(self, bm_with_fake_data):
        lat, lng = bm_with_fake_data.lookup_name("kenya")
        assert isinstance(lat, float)

    def test_lookup_name_not_found_raises(self, bm_with_fake_data):
        from biodiv_mapper.exceptions import LocationNotFoundError
        with pytest.raises(LocationNotFoundError):
            bm_with_fake_data.lookup_name("Atlantis")


# ---------------------------------------------------------------------------
# resolver.py
# ---------------------------------------------------------------------------

class TestLocationResolver:

    @pytest.fixture
    def resolver_with_fake_boundaries(self, tmp_path, tiny_gbif_gdf):
        from biodiv_mapper.resolver import LocationResolver

        resolver = LocationResolver(cache_dir=tmp_path)
        # Inject fake boundaries
        resolver._bm._layers["countries"] = _make_fake_countries_gdf()
        resolver._bm._layers["admin1"]    = _make_fake_countries_gdf()
        resolver._bm._layers["cities"]    = _make_fake_cities_gdf()
        return resolver

    def test_resolve_returns_mapping_result(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind
        from biodiv_mapper.result   import MappingResult
        result = resolver_with_fake_boundaries.resolve(
            location=london_latlon,
            kind=DatasetKind.GBIF,
            data=tiny_gbif_gdf,
        )
        assert isinstance(result, MappingResult)

    def test_resolve_with_sufficient_data_at_h3(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind
        result = resolver_with_fake_boundaries.resolve(
            location=london_latlon,
            kind=DatasetKind.GBIF,
            data=tiny_gbif_gdf,
        )
        # 12 records spread across ~0.06 degrees; resolver steps H3 resolutions
        # until a single cell accumulates >= 10 obs.  Any H3 level is correct.
        assert result.level.is_h3, (
            f"Expected H3 level, got {result.level.value} (n_obs={result.n_obs})"
        )
        assert result.n_obs >= 10

    def test_resolve_falls_back_with_empty_data(
        self, resolver_with_fake_boundaries, empty_gbif_gdf, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind
        from biodiv_mapper.result   import ResolutionLevel
        result = resolver_with_fake_boundaries.resolve(
            location=london_latlon,
            kind=DatasetKind.GBIF,
            data=empty_gbif_gdf,
        )
        # No data → must fall back to country
        assert result.level == ResolutionLevel.COUNTRY
        assert result.fallback_used is True
        assert result.fallback_reason != ""

    def test_resolve_by_name(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf
    ):
        from biodiv_mapper.datasets import DatasetKind
        result = resolver_with_fake_boundaries.resolve(
            location="London",
            kind=DatasetKind.GBIF,
            data=tiny_gbif_gdf,
        )
        assert result is not None
        assert result.n_obs >= 0

    def test_resolve_all_returns_dict(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf,
        cams_df_london, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind
        results = resolver_with_fake_boundaries.resolve_all(
            location=london_latlon,
            datasets={
                DatasetKind.GBIF: tiny_gbif_gdf,
                DatasetKind.CAMS: cams_df_london,
            },
        )
        assert DatasetKind.GBIF.value in results
        assert DatasetKind.CAMS.value in results

    def test_summary_returns_dataframe(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf,
        cams_df_london, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind
        results = resolver_with_fake_boundaries.resolve_all(
            location=london_latlon,
            datasets={
                DatasetKind.GBIF: tiny_gbif_gdf,
                DatasetKind.CAMS: cams_df_london,
            },
        )
        df = resolver_with_fake_boundaries.summary(results)
        assert isinstance(df, pd.DataFrame)
        assert "level" in df.columns
        assert len(df) == 2

    def test_cams_starts_at_h3_r4(
        self, resolver_with_fake_boundaries, cams_df_london, london_latlon
    ):
        from biodiv_mapper.datasets import DatasetKind, DATASET_START_LEVEL
        from biodiv_mapper.result   import ResolutionLevel
        assert DATASET_START_LEVEL[DatasetKind.CAMS] == ResolutionLevel.H3_R4

    def test_unknown_location_raises(
        self, resolver_with_fake_boundaries, tiny_gbif_gdf
    ):
        from biodiv_mapper.datasets  import DatasetKind
        from biodiv_mapper.exceptions import LocationNotFoundError
        with pytest.raises(LocationNotFoundError):
            resolver_with_fake_boundaries.resolve(
                location="ZzZzNonExistentPlace",
                kind=DatasetKind.GBIF,
                data=tiny_gbif_gdf,
            )

    def test_custom_threshold_forces_fallback(
        self, tmp_path, tiny_gbif_gdf, london_latlon
    ):
        from biodiv_mapper.resolver import LocationResolver
        from biodiv_mapper.datasets import DatasetKind
        from biodiv_mapper.result   import ResolutionLevel

        # Set threshold to 9999 — impossible to meet
        resolver = LocationResolver(
            cache_dir=tmp_path,
            thresholds={DatasetKind.GBIF: {"min_obs": 9999}},
        )
        resolver._bm._layers["countries"] = _make_fake_countries_gdf()
        resolver._bm._layers["admin1"]    = _make_fake_countries_gdf()
        resolver._bm._layers["cities"]    = _make_fake_cities_gdf()

        result = resolver.resolve(
            location=london_latlon,
            kind=DatasetKind.GBIF,
            data=tiny_gbif_gdf,
        )
        assert result.fallback_used is True
        assert result.level == ResolutionLevel.COUNTRY
