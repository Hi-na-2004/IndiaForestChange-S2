# IndiaForestChange-S2

[![tests](https://github.com/Hi-na-2004/IndiaForestChange-S2/actions/workflows/tests.yml/badge.svg)](https://github.com/Hi-na-2004/IndiaForestChange-S2/actions/workflows/tests.yml)

**Finding new forest clearings in India from two Sentinel-2 images taken two years apart.**

A research project: I built a new before/after Sentinel-2 dataset for Indian forests,
designed the labelling rule, and compared six deep-learning models on areas they never
saw in training. This repository has the dataset description, the labelling rule, the
training and evaluation code, the notebooks and all results.

![U-Net predictions on two held-out test areas](assets/test_examples.png)
*Held-out test tiles: a coal mine expanding into forest (top) and a hill-forest clearing
(bottom). (c) is the automatic reference mask, grey = ignored; (d) is the U-Net prediction.*

## Why this exists
Most open deforestation datasets and models are built for the Brazilian Amazon.
Indian forest loss looks different: shifting cultivation (*jhum*) in the north-east,
open-cast coal and iron-ore mines in central India, and small clearings inside
plantation mosaics in the Western Ghats. There was no labelled before/after
Sentinel-2 dataset covering these, so I built one and used it to test how well
standard segmentation and YOLO models transfer to these landscapes.

## Results at a glance
* **Best model:** U-Net (ResNet-34) trained on Indian data, **F1 0.898, IoU 0.814** on
  three test areas that were never seen in training.
* **Brazil pre-training helped the change model:** the Siamese ConvLSTM U-Net went
  from F1 0.866 to **0.896** with Brazilian weights; for the other models the change
  was between −0.013 and +0.003, which is within single-run noise.
* **Pixel models beat YOLO:** U-Net and the ConvLSTM U-Net were 6–12 F1 points ahead of
  YOLO11n / YOLO26n / YOLOv8n-seg. DeepLabV3+ (about 0.85) was only about 2 points ahead
  of the best YOLO model, which is about 8× smaller.
* **Hardest terrain:** Western Ghats (Kodagu), F1 0.72–0.80, against >0.90 for
  mining and *jhum* areas.
* **Label check:** all 15 readable "deforestation" polygons reviewed by hand in a
  validation area were real clearings.

![Test F1 by model](assets/f1_by_model.png)

## Dataset
| | |
|---|---|
| Tiles | 1,434 × (12 channels, 256 × 256 px at 10 m) |
| Areas | 17 boxes of 25.6 km × 25.6 km across 13 states |
| Dates | Nov 2023 – Jan 2024 vs Nov 2025 – Jan 2026 (same season) |
| Bands per date | B02, B03, B04, B08, B11, B12 (median of cloud-masked scenes) |
| Mask | 0 no deforestation · 1 deforestation · 255 ignore |
| Split | by whole area: train 12 areas / 934 tiles, val 2 / 200, test 3 / 300 |

**Test areas**, one for each of three of the four forest systems (the Assam mixed-forest area is in training): Hasdeo, Chhattisgarh (mining); Tamenglong,
Manipur (shifting cultivation); Kodagu, Karnataka (Western Ghats). Full list in
[`configs/aois.yaml`](configs/aois.yaml), full datasheet in
[`docs/datasheet.md`](docs/datasheet.md).

### How labels are made
No single open map is good enough as ground truth: Hansen loss also catches fire and
plantation harvest, and an NDVI drop alone also catches crop harvest. So a pixel is
called deforestation only when **two independent sources agree**:

1. It was forest at the first date (WorldCover tree cover or Hansen 2000 canopy
   ≥ 30 %, and NDVI ≥ 0.45).
2. Sentinel-2 shows NBR down ≥ 0.15 **and** NDVI down ≥ 0.10.
3. The change patch is ≥ 0.2 ha and at least 30 % of it is within 30 m of Hansen
   2024–25 loss.

Anything backed by only one source, Hansen 2023 loss, and cloud pixels are marked
**ignore** and left out of training and scoring.

![Workflow](assets/workflow.png)

## Models
| Model | Encoder | How the two dates are combined | Params |
|---|---|---|---|
| U-Net | ResNet-34 | early fusion: 12 channels in | 24.5 M |
| DeepLabV3+ | ResNet-50 | early fusion | 26.7 M |
| Siamese ConvLSTM U-Net | ResNet-34 (shared) | each date encoded separately; a ConvLSTM at every level reads (before, after) | 28.8 M |
| YOLOv8n / 11n / 26n-seg | – | 12-channel input, polygon labels | 2.9–3.4 M |

**Brazil → India transfer.** U-Net and DeepLabV3+ were first trained on the 4-band
(R, G, B, NIR) Amazon and Atlantic Forest masks of Bragagnolo et al. The first
convolution is then rebuilt band by band for the 12 channels (SWIR gets the mean
filter, weights halved for early fusion) and the output layer is reset, since the
task changes from forest to forest *loss*.
See [`src/forestchange/transfer.py`](src/forestchange/transfer.py).

**Training.** AdamW, one-cycle LR (peak 1e-3), weight decay 1e-4, flips and
90° rotations, up to 40 epochs with early stopping (patience 8 on validation F1),
weighted BCE (positive weight 10) + Dice on labelled pixels only, seed 42, one T4 GPU
(4–14 min per model). The decision threshold is tuned on the validation areas and
reused unchanged on test. Predictions average the original and flipped inputs.

## Full results
Test set, deforestation class. IN = trained on Indian data only, BR = Brazil pre-trained.

| Model | Init | F1 | IoU | Precision | Recall | Kappa | Bal. acc. |
|---|---|---|---|---|---|---|---|
| U-Net | IN | **0.898** | **0.814** | 0.894 | **0.901** | **0.897** | **0.950** |
| ConvLSTM U-Net | BR | 0.896 | 0.812 | **0.907** | 0.886 | 0.896 | 0.943 |
| U-Net | BR | 0.888 | 0.798 | 0.895 | 0.880 | 0.887 | 0.940 |
| ConvLSTM U-Net | IN | 0.866 | 0.763 | 0.891 | 0.842 | 0.865 | 0.921 |
| DeepLabV3+ | BR | 0.854 | 0.746 | 0.858 | 0.851 | 0.854 | 0.925 |
| DeepLabV3+ | IN | 0.852 | 0.742 | 0.850 | 0.853 | 0.851 | 0.926 |
| YOLO11n-seg | IN | 0.836 | 0.718 | 0.871 | 0.804 | 0.835 | 0.902 |
| YOLO26n-seg | IN | 0.833 | 0.713 | 0.810 | 0.856 | 0.832 | 0.928 |
| YOLO26n-seg | BR | 0.819 | 0.694 | 0.802 | 0.837 | 0.818 | 0.918 |
| YOLOv8n-seg | IN | 0.774 | 0.632 | 0.860 | 0.704 | 0.773 | 0.852 |

F1 by test area:

| Model | Init | Hasdeo (mining) | Tamenglong (jhum) | Kodagu (W. Ghats) |
|---|---|---|---|---|
| U-Net | IN | 0.917 | 0.913 | 0.787 |
| ConvLSTM U-Net | BR | 0.905 | 0.916 | 0.796 |
| U-Net | BR | 0.896 | 0.908 | 0.787 |
| ConvLSTM U-Net | IN | 0.854 | 0.902 | 0.757 |
| DeepLabV3+ | BR | 0.871 | 0.867 | 0.759 |
| DeepLabV3+ | IN | 0.867 | 0.867 | 0.753 |
| YOLO11n-seg | IN | 0.865 | 0.841 | 0.736 |
| YOLO26n-seg | IN | 0.863 | 0.840 | 0.721 |
| YOLO26n-seg | BR | 0.809 | 0.853 | 0.718 |
| YOLOv8n-seg | IN | 0.659 | 0.849 | 0.752 |

Sanity check of the pipeline on the Brazilian validation images (forest F1):
U-Net 0.965, DeepLabV3+ 0.954, YOLO26n 0.902, close to published numbers on that data.

Overall accuracy is above 99.7 % for every model because stable forest dominates, so
it is not used to rank them. All tables are also in [`results/`](results) as CSV.

## Running the code
```bash
pip install -r requirements.txt
pytest                      # 24 tests: label rule, metrics, models, transfer, a 2-epoch training run

# train and evaluate on the model-ready export (folder with {train,val,test}_X.npy / _Y.npy)
python scripts/train.py    --data model_ready --model unet --out runs/unet_in
python scripts/evaluate.py --data model_ready --model unet --weights runs/unet_in/best.pt

# Brazil-initialised ConvLSTM U-Net
python scripts/train.py --data model_ready --model convlstm_unet \
    --brazil-weights runs/brazil_unet.pt --out runs/convlstm_br
```

```
src/forestchange/
  labels.py     two-source label rule (forest gate, NBR/NDVI drop, Hansen confirmation, ignore class)
  dataset.py    memory-mapped PyTorch dataset with the 8 flips/rotations
  models.py     U-Net, DeepLabV3+, Siamese ConvLSTM U-Net, flip-averaged prediction
  losses.py     weighted BCE + Dice that skips ignored pixels
  metrics.py    F1, IoU, precision, recall, kappa, balanced accuracy; threshold search
  transfer.py   4-band Brazil weights -> 12-band change model
scripts/        train.py, evaluate.py, plot_results.py
configs/        the 17 areas and imagery settings
results/        all result tables as CSV
docs/           datasheet
notebooks/      the Kaggle notebooks behind the reported results
```

> **Note.** The reported numbers come from the Kaggle notebooks in
> [`notebooks/`](notebooks). `src/` is a cleaned-up, tested version of the segmentation
> setup, not the exact notebook code, so a rerun with `src/` should land close to the
> reported numbers but not match them digit for digit. The model definitions follow the
> notebook: the Siamese ConvLSTM U-Net uses 3 × 3 gates on feature maps with up to 128
> channels, 1 × 1 gates on the deeper 256- and 512-channel maps, and an absolute
> difference at the input level (28.8 M parameters, as in the original runs). `--lstm-kernel 3`
> or `--lstm-kernel 1` forces one gate size at every level.

## Limitations
* Scores measure agreement with automatic labels, not field surveys, and the models
  may partly learn the labelling rule itself.
* The manual label check covered one area with one reviewer.
* Each configuration was trained once (seed 42), so gaps of about 0.01 F1 are not
  meaningful.
* The masks show tree-cover loss only; they cannot tell a legal clearing from an
  illegal one.

Next steps: audit all test areas with more reviewers and random sampling, repeat runs
with several seeds, and add Sentinel-1 radar for cloudy scenes.

## Authors
Heena Gautam, Eshika Chaudhary, Gaurisa Sharma, and Dr. Anchal Yadav (guide),
Department of Electronics and Communication Engineering, JSS Academy of Technical
Education, Noida.

## Data credits and licence
Code: MIT ([LICENSE](LICENSE)). Contains modified Copernicus Sentinel data (2023–2026).
Hansen Global Forest Change v1.13 (CC BY 4.0, Hansen/UMD/Google/USGS/NASA) and ESA
WorldCover 2021 v200 (CC BY 4.0) were used to build the labels. Brazilian
pre-training data: Bragagnolo et al., Zenodo 10.5281/zenodo.4498086 (not included
here). See [`docs/datasheet.md`](docs/datasheet.md) for details. If you use this work,
please cite it using [`CITATION.cff`](CITATION.cff).
