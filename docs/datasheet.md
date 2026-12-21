# Datasheet: IndiaForestChange-S2 (v0.1, silver labels)

## What it is
Pairs of Sentinel-2 composites of the same place two years apart, with a per-pixel
mask of new forest loss. Built to train and test change-detection models on Indian
forest types that public deforestation datasets (mostly Brazilian) do not cover.

| | |
|---|---|
| Tiles | 1,434, each 256 × 256 px (2.56 km × 2.56 km) at 10 m |
| Areas | 17 boxes of 25.6 km × 25.6 km in 13 states |
| Forest systems | shifting cultivation (north-east), open-cast mining (central India), Western Ghats, mixed forest (Assam) |
| Dates | before: Nov 2023 – Jan 2024; after: Nov 2025 – Jan 2026 (same season, so leaf-off is not mistaken for clearing) |
| Input | 12 channels: B02, B03, B04, B08, B11, B12 for each date |
| Mask | 0 = no deforestation, 1 = deforestation, 255 = ignore |
| Positive share | 0.6 – 1.7 % of labelled pixels |

## How the masks were made
1. **Forest at the first date:** ESA WorldCover 2021 says tree cover, or Hansen
   canopy cover in 2000 was at least 30 % with no loss from 2001 to 2022; in both
   cases the before-image NDVI must be at least 0.45.
2. **Sentinel-2 evidence:** NBR fell by at least 0.15 and NDVI by at least 0.10.
3. **Hansen evidence:** a change patch larger than 0.2 ha counts only if at least
   30 % of it lies within 30 m of Hansen loss mapped for 2024–2025.
4. **Ignore:** change seen by only one source, Hansen loss dated 2023, cloud and
   no-data pixels. These pixels are skipped in training and in every metric.

The rule favours precision: it is better to leave a doubtful clearing out than to
teach the model that it is forest. `src/forestchange/labels.py` implements it.

## Splits
| Split | Areas | Tiles | Tiles with loss | Loss px (%) | Ignored px (%) |
|---|---|---|---|---|---|
| Train | 12 | 934 | 791 | 1.66 | 2.89 |
| Validation | 2 (Singrauli, Dhalai) | 200 | 108 | 0.99 | 3.09 |
| Test | 3 (Hasdeo, Tamenglong, Kodagu) | 300 | 168 | 0.56 | 1.40 |

Area list: `configs/aois.yaml`.

## Quality check
One team member reviewed candidate polygons in the Singrauli validation area in
GRASS GIS, comparing true- and false-colour before/after images.

* All 18 polygons labelled deforestation were reviewed: 15 real clearings (all mine
  expansion), 3 hidden by haze, none wrong. Precision among readable polygons:
  15/15 (95 % Wilson interval 0.80 – 1.00).
* 15 of the 375 "uncertain" polygons were reviewed: 3 real clearings, 8 no clearing,
  4 unclear, which supports keeping that class out of both classes.

Known gaps: one reviewer, one area, uncertain polygons not sampled at random, so
missed clearings (recall of the labels) are not measured. Test scores therefore
measure agreement with these labels, not with field data.

## What it cannot tell you
Masks show loss of tree cover only. They do not say whether a clearing was legal
(for example an approved mine lease) or illegal, and they do not cover plantation
harvest outside the forest gate.

## Sources and licences
| Data | Licence / terms | Credit |
|---|---|---|
| Sentinel-2 L2A (Copernicus) | free and open | "Contains modified Copernicus Sentinel data (2023–2026)" |
| Hansen Global Forest Change v1.13 | CC BY 4.0 | Hansen/UMD/Google/USGS/NASA |
| ESA WorldCover 2021 v200 | CC BY 4.0 | © ESA WorldCover project 2021 / Contains modified Copernicus Sentinel data (2021) processed by ESA WorldCover consortium |
| Amazon & Atlantic Forest masks (pre-training only, not redistributed) | see Zenodo record 10.5281/zenodo.4498086 | Bragagnolo et al. 2021 |

No Bhuvan, Planet NICFI or Google Earth imagery is included in this repository or
the dataset release; those were used only for viewing.

## Availability
The model-ready arrays (about 1.6 GB) are not stored in git. A public download
link will be added here once the dataset is released.
