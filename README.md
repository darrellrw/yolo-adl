# YOLOv11s with QNIE and ADL for Underwater Debris Detection

## Files

| File | Content |
|---|---|
| `qnie.py` | QNIE image enhancement |
| `last_qnie_preprocess.ipynb` | QNIE preprocessing of the dataset |
| `resize_dataset.ipynb` | Resize images to 640 x 640 |
| `main_code.ipynb` | ADL module and its registration in Ultralytics |
| `custom/YOLOv11s/` | Model configs |
| `last_qnie_train_261203.ipynb` | Training ADL + CIoU |
| `last_qnie_train_giou.ipynb` | Training ADL + GIoU |
| `last_qnie_train_siou.ipynb` | Training ADL + SIoU |
| `last_qnie_train_wiou.ipynb` | Training ADL + WIoU v1, v2, v3 |

## Steps

1. Install PyTorch with CUDA by following the command for your system at https://pytorch.org/get-started/locally/
   ```
   pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
   ```
2. `pip install -r requirements.txt`
3. Add ADL to Ultralytics as shown in `main_code.ipynb`
4. Put the dataset in `datasets/Underwater_garbage`
5. Run `last_qnie_preprocess.ipynb` then `resize_dataset.ipynb`
6. Run a training notebook
