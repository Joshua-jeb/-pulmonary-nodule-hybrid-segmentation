# Inference

`predict.py` performs 2D pulmonary nodule segmentation for a single CT slice image.

The preprocessing follows the `LIDCNoduleDataset` implementation in the training notebook: grayscale loading, 320 x 320 resize with linear interpolation, float32 scaling by 1/255, and grayscale replication into three channels.

The checkpoint must be the trained `best_model.pth` file. The script loads its `model_state_dict` with strict key matching. Model outputs are treated as logits, converted to probabilities with sigmoid, and thresholded at 0.5 by default.

Example (from the repository root):

```bash
python inference/predict.py \
  --image /path/to/ct_slice.png \
  --checkpoint /path/to/best_model.pth \
  --output-dir outputs
```

The script saves the resized input, probability map, and binary predicted mask. This is a research segmentation tool and is not a diagnostic system.
