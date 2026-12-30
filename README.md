# Fallowing and summer air temperature in California's Central Valley

Code and data for: Özdoğan M, Melton F and Abatzoglou J, *Fallowing and reduced irrigation increase summer air temperature in California's Central Valley* (submitted to Environmental Research Letters).

The study maps irrigated land that was idle (not irrigated in summer) at 30 m for every summer from 2008 to 2024 and relates it to daily temperature at 85 weather stations.

## Reproduce the paper

Python 3.11 was used.

```
pip install -r requirements.txt
python run_all.py
```

This takes about a minute and needs no downloads or accounts. It runs the scripts in `analysis/`, writes numbers to `results/` and figures to `figures/`, and compares about 270 entries from the paper (`paper_numbers.txt`) with the results.

| Script | Paper |
|---|---|
| `01_main_model.py` | Table 1, Table S7, main tests in sections 3.1 and 3.4 and text S2 |
| `02_other_explanations.py` | Table 2, Table S6, section 3.3 |
| `03_timing.py` | Figures 3 and S4, Tables S4 and S5, nights |
| `04_station_records.py` | Section 3.4, text S4, Table S8 |
| `05_own_baseline.py` | Figures 1 and S3, Table S3 |
| `06_station_pairs.py` | Text S6, Figure S7 |
| `07_distance.py` | Text S3, Figure S5 |
| `08_size_and_heat_budget.py` | Section 3.5, text S5, Table S9, Figure S6 |
| `09_earlier_temperatures.py` | Table S2 |
| `11_other_figures.py` | Figures 2, S1 and S2 |

The model itself is in `cvidle/model.py`. Table S10 collects numbers from several scripts. Scripts can be run one at a time; `08` needs the results of `03`, and `11` those of `01`, `02` and `04`. `results/figure_*_data.csv` hold plotted values and `station_jumps.csv` the jumps found in the station records.

Three results cannot be recomputed from the files here, because their inputs are not included. They are saved in `results/`, with the scripts that made them in `data_preparation/`:

- `daily_wind_test.csv` (text S3) needs the daily station records.
- `10_map_accuracy.csv` (text S1 and Table S1) needs the NASA classes at the training points.
- `nasa_2013_2014.csv` (two rows of Table S1) needs the NASA maps for 2013 and 2014.

The statement in text S1 that 100 and 300 trees give the same class at 99.4% of points needs Google Earth Engine and the NASA classes (`03_make_idle_maps.py compare NASA_FOLDER`).

## Data in this repository

All files are in `data/`. Idle shares are fractions of irrigated land from 0 to 1, temperatures are in °C, vapor pressure is in kPa and evapotranspiration in mm.

| File | Content |
|---|---|
| `idle_maps/idle_YYYY.tif` | Yearly 30 m maps of all mapped cropland. 0 no clear view, 1 green in summer, 2 idle; +10 developed and +20 orchard or vineyard in that year's Cropland Data Layer; 255 outside. `idle_maps.qml` is a QGIS style |
| `stations.csv` | Stations considered, with prevailing summer wind direction |
| `station_summer_temperature.csv` | June–August mean daily maximum (`tmax`) and minimum (`tmin`); some records run past 2024, which the analysis does not use |
| `station_month_temperature.csv`, `station_hot_days_and_vapor.csv` | Monthly means; ten hottest days, hottest day, days at or above 38 °C, vapor pressure |
| `station_summer_tmax_1988_2007.csv` | Earlier summers, for the placebo test in Table S2 |
| `winter_month_tmax.csv`, `winter_stations.csv` | November–March means, used only to search for jumps in the records |
| `cimis_*.csv` | CIMIS hour-of-day means, night minimum by wind, mean wind, and summer means under stricter flags |
| `noaa_station_changes.csv` | Documented station changes used in text S4 |
| `idle_share_*.csv`, `idle_rings_by_station.csv` | Idle shares around stations by radius, definition, direction and distance ring |
| `station_covariates.csv`, `station_reference_et.csv`, `rangeland_greenness_by_month.csv` | Rangeland greenness (MODIS), October–May rainfall and reference evapotranspiration (gridMET), ERA5-Land temperature |
| `station_surroundings.csv`, `station_gridded_temperature.csv`, `daily_afternoon_wind.csv.gz` | Land cover around stations (NLCD 2016); Daymet and PRISM at stations; ERA5-Land afternoon wind |
| `grid_1km.npz`, `monthly_1km.npz` | 990 m grid: irrigated and idle pixels per cell (of 1,089), MODIS surface temperature and greenness, OpenET evapotranspiration. `cell` is the position in the full 877 × 545 grid |
| `prism_9km.npz`, `surface_energy_inputs.npz` | PRISM temperature; albedo and radiation at cells that switched between idle and cropped |
| `classifier_points.csv`, `classifier_samples.csv.gz` | Random cropland points used for training and testing, with state survey classes for 2014 and 2022, and their Landsat measures by year |

Irrigated land is defined as pixels that were green in at least three of the 17 summers. The maps show all mapped cropland, so apply that rule before computing shares; `data_preparation/04_idle_share_from_maps.py` does this.

## Getting the original station data

Daily and hourly station records are not redistributed here. Both sources are free.

**CIMIS** (California Department of Water Resources): create an account at <https://et.water.ca.gov> (the CIMIS site, formerly <https://cimis.water.ca.gov>), request a web API key, and run

```
export CIMIS_KEY=your_key
python data_preparation/01_download_cimis.py raw --test
python data_preparation/01_download_cimis.py raw
```

**NOAA GHCN-Daily**: no account is needed. Files come from <https://www.ncei.noaa.gov/data/global-historical-climatology-network-daily/access/>, with the station list and inventory from <https://www.ncei.noaa.gov/pub/data/ghcn/daily/>.

```
python data_preparation/01_download_noaa.py raw
```

Then rebuild the station tables. This overwrites tables in `data/`, so work in a copy and make sure the downloads are complete:

```
python data_preparation/02_station_tables.py raw
```

Both agencies revise their archives, so new downloads may differ slightly from the tables here, which use files downloaded in December 2026. `station_summer_tmax_1988_2007.csv` comes from an older download of the same two networks (daily values to 2015; a summer is used if no more than 18 days are missing) and is not rebuilt by these scripts.

## Rebuilding the other inputs

| Script in `data_preparation/` | Purpose |
|---|---|
| `01_noaa_station_histories.py` | Lists changes at NOAA stations from the Historical Observing Metadata Repository |
| `03_make_idle_maps.py` | Makes the idle maps from Landsat in Google Earth Engine |
| `04_idle_share_from_maps.py` | Idle shares around stations and on the 990 m grid from the maps (about two minutes; `--check` compares without writing) |
| `05_compare_nasa_2013_2014.py` | Comparison with NASA maps |
| `06_earth_engine_tables.py` | Climate, satellite and land-cover tables (`--check` compares without writing) |
| `07_daily_wind_test.py` | Daily test of idle land upwind |
| `08_map_accuracy.py` | Accuracy of the classifier; needs the NASA classes at the training points |

The scripts update the tables shipped here and use some of them as input (the station list in `stations.csv`, for example), so start from the shipped files. The state survey classes in `classifier_points.csv` were read from the Statewide Crop Mapping polygons at the point locations.

Scripts 03 and 06 need a Google Earth Engine account, a one-time `earthengine authenticate`, and `export EE_PROJECT=your_project`.

## Training data

The classifier was trained at about 4,000 random cropland points with classes from the NASA fallowed-area maps for summer 2011 and 2015 (Melton et al., 2015). The point locations are in `classifier_points.csv`. The NASA classes and maps are not included and can be requested from Forrest Melton, NASA Ames Research Center.

## Sources

Landsat Collection 2 (USGS); MODIS MYD11A2, MYD13A2, MOD13A2, MOD13Q1, MYD13Q1 and MCD43A3 v6.1 (NASA LP DAAC); OpenET ensemble v2.0; gridMET; ERA5-Land (Copernicus); PRISM AN (Oregon State University); Daymet v4 (ORNL DAAC); Cropland Data Layer (USDA NASS); National Land Cover Database 2016 (USGS); Statewide Crop Mapping 2014 and 2022 (California Department of Water Resources, Land IQ); CIMIS (California Department of Water Resources); GHCN-Daily and HOMR (NOAA NCEI). Please cite the original providers when using these data.

Contains modified Copernicus Climate Change Service information (2008–2024). Neither the European Commission nor ECMWF is responsible for any use that may be made of the Copernicus information or data it contains. OpenET data are used under CC BY 4.0 and were averaged to the 990 m grid and to station surroundings.

## License

Code is under the MIT License (`LICENSE`). The idle maps and the derived tables in `data/` and `results/` are under the Creative Commons Attribution 4.0 International License (`LICENSE-DATA.txt`). Values taken from the providers listed above remain under the terms of those providers.
