# Federated Learning Experiment

This directory documents the three-round simulated Federated Averaging (FedAvg) experiment reported in this project.

## Source implementation

The original executable experiment is preserved in:

`notebooks/02_research_experiments.ipynb`

The notebook contains the patient-level partitioning into three clients, client data loaders, local training, aggregation for rounds 1–3, validation, Grad-CAM visualisation, and consolidated validation history.

The notebook is the authoritative implementation. It depends on model, dataset, split, and loader objects defined in earlier cells. This folder therefore documents the experiment; it does not claim to provide a standalone command-line training program.

## Recorded configuration

| Setting | Value |
|---|---:|
| Simulated clients | 3 |
| Local epochs per round | 1 |
| Maximum batches per client per round | 20 |
| Batch size | 8 |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Communication rounds | 3 |
| Aggregation | Sample-weighted FedAvg |
| Validation threshold | 0.60 |

The clients are simulated on one experimental environment using patient-level partitions from the LIDC-IDRI training portion. This is not training across independent hospitals or institutions. Differential privacy and secure aggregation are not implemented.

## Recorded validation history

See [`three_round_federated_history.csv`](three_round_federated_history.csv). These values are transcribed from the consolidated history in the original notebook and have not been independently recomputed during repository packaging.

## Reproducing the experiment

1. Install dependencies from the repository's `requirements.txt`.
2. Obtain and prepare the LIDC-IDRI dataset according to the main training notebook.
3. Run the setup, model, dataset, and split cells in `02_research_experiments.ipynb`.
4. Execute the federated partitioning, configuration, training, aggregation, and evaluation cells in sequence.
5. Save generated checkpoints and result files to your own output directory.

Use the notebook as the source of truth for the experimental implementation and context.
