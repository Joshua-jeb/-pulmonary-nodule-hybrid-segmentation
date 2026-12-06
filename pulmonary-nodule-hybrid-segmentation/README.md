# Patient-Independent Pulmonary Nodule Segmentation

Research code for a hybrid deep-learning approach to 2D pulmonary nodule segmentation in CT slices. The repository contains the model implementation, an inference script, and the original research notebooks used for centralised training, additional experiments, and LNDb external validation.

> **Research prototype:** This code is intended for research and educational use. It is not a medical device and must not be used for clinical diagnosis or treatment decisions.

## Model overview

The corrected centralised model combines:

- EfficientNet-B4 encoder
- U-Net++ decoder
- Sequential channel and position attention modules (CAM followed by PAM)
- Transformer-based feature refinement
- One-channel segmentation output

The verified checkpoint configuration uses 320 × 320 inputs, batch size 8, learning rate 0.0001, 20 training epochs, and combined binary cross-entropy plus soft Dice loss. The best saved checkpoint was from epoch 10, with validation Dice 0.7615987.

The checkpoint was tested against the repository model with strict state-dictionary loading (`All keys matched successfully`). A forward-pass test returned an output of shape `(1, 1, 320, 320)` for an input of shape `(1, 3, 320, 320)`.

## Repository layout

```text
pulmonary-nodule-hybrid-segmentation/
├── models/
│   ├── __init__.py
│   ├── attention.py
│   ├── transformer.py
│   └── hybrid_model.py
├── inference/
│   ├── predict.py
│   └── README.md
├── notebooks/
│   ├── 01_centralised_hybrid_training.ipynb
│   ├── 02_research_experiments.ipynb
│   └── 03_lndb_external_validation.ipynb
├── results/
│   └── example_inference/
│       └── lidc_test_sample_comparison.png
├── requirements.txt
├── .gitignore
└── README.md
```

The three notebooks are copies of the original uploaded notebooks; their cell contents have not been rewritten as part of repository packaging. They may contain Google Drive paths and environment-specific setup cells that need to be adapted when run in a different environment.

## Installation

Python 3.10 or later is recommended. Create and activate a virtual environment, then install the dependencies:

```bash
pip install -r requirements.txt
```

## Inference

The trained checkpoint is distributed separately from this Git repository. Obtain `best_model.pth` from the project maintainers or the linked research artifact when one is published.

Run inference on a 2D CT slice image:

```bash
python inference/predict.py \
  --image /path/to/ct_slice.png \
  --checkpoint /path/to/best_model.pth \
  --output-dir outputs \
  --threshold 0.5
```

The script saves the resized input, probability map, and binary mask. The preprocessing implemented in the script reads a grayscale image, resizes it to 320 × 320 using linear interpolation, scales pixel values to `[0, 1]`, and replicates the grayscale image into three channels. The binary mask uses the supplied threshold (0.5 by default).

## Data and checkpoint

The LIDC-IDRI and LNDb datasets are **not included** in this repository. Users must obtain the datasets from their respective authorised sources and comply with their terms of use. No patient dataset or raw CT archive should be committed to this repository.

The trained checkpoint (`best_model.pth`, approximately 250 MB) is also not included. GitHub's ordinary repository workflow is not suitable for storing this large binary checkpoint. Publish it separately through an appropriate research-artifact repository (for example, Zenodo) or provide an authorised download link, then add that permanent link here.

## Experiments and interpretation

The centralised hybrid segmentation experiment is the primary model implementation. Federated-learning experiments and external LNDb validation are documented in the research notebooks and should be interpreted according to their stated experimental settings. The example comparison image is one held-out test-sample illustration; its individual Dice/IoU values must not be interpreted as aggregate test performance.

## Reproducibility notes

- The model implementation was checked against the supplied trained checkpoint using strict state-dictionary loading.
- The inference script was run successfully on a held-out LIDC test image and generated a resized input, probability map, and binary mask.
- Reproducing training and evaluation requires the datasets, the original split/index artifacts, compatible library versions, and the paths/configuration referenced by the notebooks.
- Review notebook paths and dependencies before running in a fresh environment.

## Citation

If you use this code, please cite the associated research manuscript once its publication details are finalised. A formal citation file and DOI can be added when the manuscript and software release are ready.

## License

No open-source license has been applied yet. Add a license only after the authors have agreed on the terms under which this code may be reused.

## Authors

- Joshua Jebaraj W
- Hari Vignesh M
- Rampriya R S
