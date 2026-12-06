# Hybrid Deep Learning Framework for Pulmonary Nodule Segmentation

A research-oriented deep learning framework for pulmonary nodule segmentation from CT images using an EfficientNet-B4 encoder, U-Net++ decoder, Dual Attention and Transformer-based feature modelling.

## 1. Overview

Accurate pulmonary nodule segmentation in computed tomography (CT) images is an important task in computer-aided lung analysis. However, segmentation remains challenging because nodules vary in size, shape, texture and appearance, and may have low contrast with surrounding lung tissue.

This project investigates a hybrid deep learning architecture that combines convolutional feature extraction, attention mechanisms and Transformer-based feature modelling to segment pulmonary nodules.

The research includes three distinct components:

1. Centralised hybrid segmentation using LIDC-IDRI.
2. A simulated Federated Learning experiment using patient-level data partitions.
3. External validation using the LNDb dataset.

These experiments are reported separately.

## 2. Proposed Architecture

The centralised segmentation model combines:

- **EfficientNet-B4:** Pretrained encoder for hierarchical feature extraction.
- **U-Net++:** Nested decoder architecture for multi-scale feature reconstruction.
- **Dual Attention:** Channel Attention Module (CAM) and Position Attention Module (PAM) for feature refinement.
- **Transformer Block:** Multi-head self-attention for modelling long-range spatial relationships.

### Architecture configuration

| Component | Configuration |
|---|---|
| Input resolution | 320 × 320 |
| Input channels | 3 (grayscale replicated) |
| Encoder | EfficientNet-B4 |
| Decoder | U-Net++ |
| Attention | CAM + PAM |
| Transformer embedding | 448 |
| Attention heads | 4 |
| Transformer tokens | 100 |
| Loss function | BCE + Soft Dice |
| Output | Binary segmentation mask |
| Prediction threshold | 0.5 |

The model uses a sigmoid output for pixel-wise segmentation.

## 3. Dataset and Preprocessing

### LIDC-IDRI

The centralised experiment uses the LIDC-IDRI lung CT dataset.

The patient-independent experimental split contains:

| Split | Patients | Samples |
|---|---:|---:|
| Training | 611 | 10,968 |
| Validation | 131 | 2,398 |
| Testing | 132 | 2,111 |
| **Total** | **874** | **15,477** |

Preprocessing includes:

- CT image preparation and grayscale conversion.
- Resizing images to 320 × 320.
- Normalisation to the range [0, 1].
- Replication of grayscale images into three channels.
- Combining radiologist masks using pixel-wise maximum.
- Nearest-neighbour interpolation for mask resizing.

### LNDb

The LNDb dataset is used for a separate external validation experiment.

The evaluation includes 1,007 annotations from 210 patients. A total of 26 annotations were excluded.

The external preprocessing uses a CT intensity window of [-1000, 400] HU. This preprocessing is not fully harmonised with the LIDC-IDRI pipeline.

## 4. Experimental Components

### Experiment 1: Centralised Hybrid Segmentation

The proposed EfficientNet-B4 + U-Net++ architecture incorporates Dual Attention and a Transformer block.

The model was trained using BCE + Soft Dice loss.

The best saved checkpoint was obtained at epoch 10, with a best validation Dice score of approximately 0.7616. Training history is retained separately for all 20 epochs.

### Experiment 2: Simulated Federated Learning

A separate Federated Learning experiment was conducted using three simulated clients.

The experiment uses:
- Patient-level data partitioning.
- Local model training.
- Sample-weighted Federated Averaging (FedAvg).
- Three communication rounds.
- One local epoch per client per round.
- A maximum of 20 batches per client per round.

This is a simulation within a single computing environment. It does not represent deployment across independent hospitals.

### Experiment 3: External Validation

The trained centralised hybrid model was evaluated separately using LNDb annotations to investigate its performance on an external dataset.

The results are reported independently from the LIDC-IDRI test results.

## 5. Centralised Evaluation Results

### LIDC-IDRI test performance

| Metric | Result |
|---|---:|
| Mean Dice | 0.7431 |
| Median Dice | 0.8176 |
| Mean IoU | 0.6298 |
| Pooled Dice | 0.8019 |
| Pooled IoU | 0.6693 |
| Precision | 0.8506 |
| Recall | 0.7585 |
| Specificity | 0.9988 |
| Accuracy | 0.9968 |

Test samples: 2,111.

Mean Dice represents the average of per-image Dice scores, while pooled Dice is calculated over all evaluated pixels. These metrics are therefore not interchangeable.

## 6. Federated Learning Results

The simulated Federated Learning experiment produced the following validation results:

| Round | Dice (%) | IoU (%) | Precision (%) | Recall (%) |
|---|---:|---:|---:|---:|
| 1 | 73.862 | 62.083 | 77.755 | 78.735 |
| 2 | 74.450 | 62.788 | 77.834 | 79.665 |
| 3 | 74.694 | 63.150 | 78.735 | 79.561 |

These results belong to the separate Federated Learning pilot and should not be interpreted as the centralised model's test performance.

## 7. External Validation Results

### LNDb performance

| Metric | Result |
|---|---:|
| Annotation mean Dice | 0.7473 |
| Annotation mean IoU | 0.6279 |
| Pooled Dice | 0.7823 |
| Pooled IoU | 0.6424 |
| Precision | 0.8411 |
| Recall | 0.7311 |

Evaluated annotations: 1,007.

Patients: 210.

Excluded annotations: 26.

## 8. Explainability

Grad-CAM visualisations are included to inspect the spatial regions contributing to the model's segmentation-related feature responses.

The repository contains separate visualisation outputs for:

- Centralised hybrid segmentation.
- Simulated Federated Learning.

These visualisations provide qualitative inspection rather than clinical validation or proof of model interpretability.

## 9. Repository Structure

```text
pulmonary-nodule-hybrid-segmentation/
│
├── federated_learning/
│
├── inference/
│   ├── predict.py
│   └── README.md
│
├── models/
│   ├── __init__.py
│   ├── attention.py
│   ├── hybrid_model.py
│   └── transformer.py
│
├── notebooks/
│   ├── 01_centralised_hybrid_training.ipynb
│   ├── 02_research_experiments.ipynb
│   └── 03_lndb_external_validation.ipynb
│
├── results/
│   ├── centralised/
│   ├── external_validation/
│   ├── gradcam/
│   │   ├── centralised/
│   │   └── federated_learning/
│   └── example_inference/
│
├── README.md
├── requirements.txt
└── .gitignore
```

## 10. Installation

Clone the repository:

```bash
git clone https://github.com/Joshua-jeb/-pulmonary-nodule-hybrid-segmentation.git

cd -pulmonary-nodule-hybrid-segmentation
```

Install the dependencies:

```bash
pip install -r requirements.txt
```

Refer to the `inference/README.md` file for prediction instructions.

The original research notebooks are available in the `notebooks/` directory.

## 11. Reproducibility and Limitations

- The experiments use public CT datasets.
- The centralised evaluation follows a patient-independent split.
- Federated Learning is simulated using three clients in a single environment.
- No differential privacy or secure aggregation mechanism is implemented.
- LNDb preprocessing differs from the LIDC-IDRI preprocessing pipeline.
- Grad-CAM results are qualitative and are not a substitute for clinical validation.
- Reported metrics describe the evaluated experimental configurations and should not be interpreted as clinical diagnostic performance.

## 12. Future Work

Potential future research directions include:

- Improving segmentation of small pulmonary nodules.
- Investigating more robust cross-dataset preprocessing.
- Evaluating Federated Learning under more realistic distributed settings.
- Exploring stronger feature fusion and attention mechanisms.
- Conducting further external validation.

## 13. Acknowledgements

This research uses the publicly available LIDC-IDRI and LNDb datasets.

The work is intended for academic and research purposes.

## 14. Disclaimer

This project is an academic research implementation. It is not intended for clinical diagnosis, treatment decisions or direct medical use.
