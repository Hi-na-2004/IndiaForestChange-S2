# Notebooks

The experiments in the paper were run as Kaggle notebooks on one NVIDIA T4 GPU.
They are included here with outputs cleared (run them on Kaggle with the GPU T4 accelerator):

| Notebook | What it does |
|---|---|
| `India_Forest_Dataset_Builder.ipynb` | Downloads Sentinel-2, Hansen and WorldCover for the 17 areas, builds composites, applies the label rule, writes tiles and QC files |
| `India_Forest_Model_Ready_Export.ipynb` | Turns the tiles into `{train,val,test}_X.npy` / `_Y.npy`, the normalisation stats and a YOLO polygon dataset |
| `Deforestation_Brazil_India_Comparison.ipynb` | Brazil pre-training, U-Net / DeepLabV3+ / ConvLSTM U-Net training on India with and without Brazil weights, YOLOv8n/11n/26n-seg, and the paper tables |

The `src/forestchange` package and `scripts/` are a cleaned-up, tested version of the
segmentation part of these notebooks, so the setup can be read and rerun without
Kaggle. The YOLO runs use Ultralytics directly and live only in the notebook.
