# biodiv-mapper

Hierarchical spatial resolution mapper for biodiversity datasets.

Resolves any location to the **finest spatial unit that has sufficient
observations**, falling back through a configurable hierarchy:

```
H3_R7 (~5 km²) → H3_R6 (~36 km²) → H3_R5 (~252 km²) → H3_R4 (~1 770 km²)
  → city → admin-1 → country
```

Supported datasets: **GBIF**, **MODIS NDVI**, **MODIS land cover**,
**GHSL**, **CAMS air quality**.

---

## Installation

```bash
pip install biodiv-mapper
```

Or from source (Databricks — paste into a `%pip` cell):

```python
%pip install git+https://github.com/yourorg/biodiv-mapper.git
```

### Dependencies

| Package      | Version | Purpose                                  |
|-------------|---------|------------------------------------------|
| geopandas   | ≥ 1.0   | Spatial operations, boundary files       |
| shapely     | ≥ 2.0   | Geometry                                 |
| rasterio    | ≥ 1.4   | Reading GeoTIFF rasters                  |
| rasterstats | ≥ 0.20  | Zonal statistics on rasters              |
| h3          | ≥ 3.7   | Hexagonal grid cells (h3 4.x also works) |
| pandas      | ≥ 2.0   | Tabular data                             |
| requests    | ≥ 2.28  | Downloading Natural Earth boundaries     |

---

## Quick start

```python
from biodiv_mapper import LocationResolver, DatasetKind

# Initialise once — downloads Natural Earth boundary files on first run
# (~10 MB total, cached at ~/.biodiv_mapper/boundaries/)
resolver = LocationResolver()

# ── Resolve a single dataset at a coordinate ──────────────────────────
result = resolver.resolve(
    location=(51.5074, -0.1278),   # London
    kind=DatasetKind.GBIF,
    data=gbif_gdf,                 # GeoDataFrame with Point geometry column
)

print(result)
# MappingResult(level='h3_r6', unit='H3:86194ad4fffffff', n_obs=143, dataset='gbif')

print(result.level)        # ResolutionLevel.H3_R6
print(result.unit_id)      # '86194ad4fffffff'
print(result.n_obs)        # 143
print(result.fallback_used)# False
print(result.stats)        # {'n_records': 143, 'n_species': 47, ...}

# ── Resolve a named location ───────────────────────────────────────────
result = resolver.resolve(
    location="Nairobi",
    kind=DatasetKind.GHSL,
    data="/data/ghsl/GHS_BUILT_S_E2020_GLOBE_R2023A_4326_100_V1_0.tif",
)

# ── All datasets at once ───────────────────────────────────────────────
results = resolver.resolve_all(
    location="Kazakhstan",
    datasets={
        DatasetKind.GBIF:       gbif_gdf,
        DatasetKind.MODIS_NDVI: "/data/ndvi/ndvi_2020.tif",
        DatasetKind.MODIS_LC:   "/data/lc/lc_2020.tif",
        DatasetKind.GHSL:       "/data/ghsl/ghsl_2020.tif",
        DatasetKind.CAMS:       cams_df,
    },
)

# Summary table — display() works in Databricks
summary_df = resolver.summary(results)
print(summary_df.to_string())
```

---

## Dataset input formats

### GBIF

```python
import geopandas as gpd

gbif_gdf = gpd.GeoDataFrame(
    df,
    geometry=gpd.points_from_xy(df["decimalLongitude"], df["decimalLatitude"]),
    crs="EPSG:4326",
)
# Required column: geometry (Point)
# Optional columns: species, year, taxonRank
```

### MODIS NDVI / MODIS LC / GHSL

Pass a file path (or list of paths for multi-year analysis):

```python
# Single raster
result = resolver.resolve(
    location=(lat, lng),
    kind=DatasetKind.MODIS_NDVI,
    data="/data/modis/ndvi_2020_01.tif",
)

# Multiple rasters (e.g. all months in a year)
import glob
ndvi_paths = sorted(glob.glob("/data/modis/ndvi_2020_*.tif"))
result = resolver.resolve(
    location=(lat, lng),
    kind=DatasetKind.MODIS_NDVI,
    data=ndvi_paths,
)
```

GeoTIFFs must be in **WGS-84 (EPSG:4326)** or be reprojected before passing.
Use `gdalwarp -t_srs EPSG:4326` or the QGIS Warp tool if needed.

### CAMS air quality

```python
# DataFrame with at minimum: lat, lon, date (or year + month)
# Plus metric columns: no2_ugm3, pm25_ugm3, o3_ugm3, etc.
cams_df = pd.read_csv("cams_eac4_monthly.csv")
# Expected columns: lat, lon, date, no2_ugm3, pm25_ugm3

result = resolver.resolve(
    location=(lat, lng),
    kind=DatasetKind.CAMS,
    data=cams_df,
)
```

---

## Resolution hierarchy

| Level    | H3 res | Approx. area   | Best for                         |
|----------|--------|----------------|----------------------------------|
| H3_R7    | 7      | ~5 km²         | GHSL 100 m, MODIS 500 m LC       |
| H3_R6    | 6      | ~36 km²        | MODIS 1 km NDVI, dense GBIF      |
| H3_R5    | 5      | ~252 km²       | Sparse GBIF, coarse rasters      |
| H3_R4    | 4      | ~1 770 km²     | CAMS ~80 km pixels               |
| city     | —      | variable       | Natural Earth populated places   |
| admin1   | —      | variable       | State / province polygons        |
| country  | —      | variable       | Country polygons (final fallback)|

**Start levels per dataset** (configured in `datasets.py`):

| Dataset    | Start level | Rationale                              |
|-----------|-------------|----------------------------------------|
| GBIF       | H3_R7       | Point data supports finest resolution  |
| MODIS NDVI | H3_R6       | 1 km pixels → ≥9 pixels at R6         |
| MODIS LC   | H3_R7       | 500 m pixels                          |
| GHSL       | H3_R7       | 100 m pixels                          |
| CAMS       | H3_R4       | ~80 km native resolution               |

---

## Custom thresholds

```python
resolver = LocationResolver(
    thresholds={
        DatasetKind.GBIF: {
            "min_obs": 25,              # stricter: need 25 records
        },
        DatasetKind.MODIS_NDVI: {
            "min_valid_pixels": 25,     # 5×5 pixel minimum
            "min_coverage_pct": 0.50,   # 50 % coverage required
        },
        DatasetKind.CAMS: {
            "min_obs": 12,              # full year of months
        },
    }
)
```

---

## Reference boundaries

Downloaded automatically on first use from Natural Earth
(no registration required):

| Layer           | Source                                | Cached as           |
|----------------|---------------------------------------|---------------------|
| Countries 110 m | Natural Earth 110m cultural           | ne_countries.gpkg   |
| Admin-1 10 m    | Natural Earth 10m cultural            | ne_admin1.gpkg      |
| Cities 10 m     | Natural Earth 10m populated places    | ne_cities.gpkg      |

Default cache location: `~/.biodiv_mapper/boundaries/`

Override with:
```python
resolver = LocationResolver(cache_dir="/dbfs/FileStore/boundaries/")
```

---

## Databricks notes

```python
# Install in a cluster init script or notebook:
%pip install biodiv-mapper

# Use DBFS paths for rasters:
resolver = LocationResolver(cache_dir="/dbfs/FileStore/biodiv_mapper_cache/")

result = resolver.resolve(
    location="Uganda",
    kind=DatasetKind.GHSL,
    data="/dbfs/FileStore/data/ghsl/GHS_BUILT_S_E2020.tif",
)

# Summary table works with Databricks display():
display(resolver.summary(results))
```

---

## Licence

MIT
