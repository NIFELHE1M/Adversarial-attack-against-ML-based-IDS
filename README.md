# AI-Based Intrusion Detection System (IDS-IA)

An experimental study of adversarial robustness for binary intrusion detection on the UNSW-NB15 tabular network-flow dataset. The project trains baseline classifiers, generates constrained feature-space evasion examples against an MLP, and evaluates adversarial fine-tuning against those saved examples.



## Project goals

1. Prepare UNSW-NB15 flow records for normal-versus-attack classification.
2. Train and evaluate Random Forest and multilayer perceptron (MLP) baselines.
3. Search for TCP-coherent feature-space variants that evade the baseline MLP.
4. Generate training-only adversarial examples, fine-tune an MLP, and replay the Phase 2 variants to measure transfer robustness.

## Dataset

Download the official **UNSW-NB15 Training and Testing Sets** from the [UNSW Canberra dataset page](https://research.unsw.edu.au/projects/unsw-nb15-dataset). Place the two CSV files at these paths before preparing data:

```text
data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_training-set.csv
data/raw/unsw_nb15/Training and Testing Sets/UNSW_NB15_testing-set.csv
```

The raw dataset is intentionally excluded from Git. The prepared arrays and experiment outputs currently in the repository are derived artifacts; they do not replace the original source files when rerunning preprocessing.

## Findings in the saved reports

The preprocessing manifest records 140,272 training rows, 35,069 validation rows, and 82,332 official test rows, with 192 encoded features. Numeric features are standardized and categorical features one-hot encoded; preprocessing is fitted on the training split. Labels are `0 = normal` and `1 = attack`.

| Model / experiment | Key saved result |
| --- | --- |
| Random Forest baseline | Test attack recall 96.05%, attack F1 91.80%, ROC AUC 97.95% |
| MLP baseline | Test attack recall 95.35%, attack F1 88.47%, ROC AUC 97.08% |
| Phase 2 MLP evasion | 5,049 of 13,558 initially detected TCP attack rows evaded the baseline (37.24%); all reported examples passed the configured bounds, type, immutable-feature, and audited arithmetic checks |
| Phase 3 transfer replay | The adversarially fine-tuned MLP detected 4,893 of those 5,049 saved baseline evasions (96.91%); 156 still evaded it |

Metrics above are transcribed from `reports/results/`. Phase 2 uses CAA (CAPGD followed by MOEVA) with a `tcp_coherent` profile and an L-infinity budget of 0.15 in scaled feature space. The evaluated mutable fields are `ackdat`, `dttl`, `dwin`, `sttl`, `swin`, `synack`, and `tcprtt`. Phase 3's augmentation is generated from training rows only; the official test partition is reserved from training/model selection. See the JSON reports and final report for full methodology and per-category results.

## Quick start: open the saved demonstrations

The notebooks replay included outputs and saved variants; they do not regenerate the CAA search. Python 3.12 is required. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[deep-learning]" notebook
python -m notebook
```

Open either notebook under `notebooks/` and run its cells in order:

- `phase2_mlp_evasion_demo.ipynb` — baseline and three illustrative evasion cases.
- `phase3_mlp_defense_demo.ipynb` — adversarial fine-tuning results and replay on the defended MLP.

To run Jupyter without activating the environment, use `& .\.venv\Scripts\python.exe -m notebook`. Stop the server with **Ctrl+C** in the PowerShell window.

## Reproduce the workflow

Install the project and optional dependencies in a Python 3.12 virtual environment. The following commands assume PowerShell and an activated `.venv`.

### 1. Prepare the data and train reference models

```powershell
python -m pip install -e ".[deep-learning,adversarial]"
python -m ids_ia.data.prepare
python -m ids_ia.models.train_reference --trees 100 --jobs 6
python -m ids_ia.models.train
python -m ids_ia.evaluation.plot_results
```

Preprocessing reads the official training and testing CSV files, creates a stratified validation split from the training partition, fits the encoders/scaler on training data, and saves arrays, a manifest, and the fitted preprocessor. The Random Forest and MLP use validation data to select thresholds subject to a minimum attack-recall criterion; test metrics are for final evaluation.

### 2. Generate Phase 2 evasion examples

The supplied PowerShell script runs cohort selection and adapter export, obtains TabularBench into `.tools/` if needed, builds its Docker image, executes the CAA attack, then generates plots. Docker Desktop must be installed and running.

```powershell
.\scripts\run_phase2_mlp_main_evaluation.ps1
```

The script defaults to `tcp_coherent`, epsilon `0.15`, 30 CAPGD steps, 20 generations, and 20 offspring. The experiment targets correctly detected attack rows in its supported TCP cohort, not all rows of the test set.

### 3. Generate training augmentation and fine-tune the defense

The Phase 3 script selects an attack cohort from the training partition, creates constrained CAPGD variants in Docker, and fine-tunes from the clean baseline checkpoint.

```powershell
.\scripts\run_phase3_adversarial_training.ps1
```

The defaults include up to 3,000 source rows, epsilon `0.15`, 10 attack steps, and adversarial-example repeat factor 4. The script intentionally leaves the official test partition out of training and model selection.

### 4. Replay and plot transfer results

After Phase 3 completes, replay the saved Phase 2 variants against the defended model and generate the defense plots:

```powershell
python -m ids_ia.evaluation.replay_transfer
python -m ids_ia.evaluation.plot_phase3_defense
```

This evaluates transfer of the existing variants; it does not generate a new attack against the defended model.

## Repository map

```text
src/ids_ia/
  data/           Dataset preparation
  models/         MLP and Random Forest training
  attacks/        Cohort selection, CAA adapters, attack execution and metrics
  defenses/       Adversarial fine-tuning
  evaluation/     Replay and plot generation
data/
  raw/            Downloaded source dataset (ignored by Git)
  processed/      Encoded arrays and preprocessing manifest
artifacts/
  models/         Fitted preprocessing and model checkpoints
  runs/           Cohorts, adapters, generated examples and row-level results
reports/
  results/        Machine-readable experiment summaries
  figures/        Generated charts
notebooks/        Saved Phase 2 and Phase 3 demonstrations
scripts/          PowerShell orchestration for Phase 2 and Phase 3
```

The final written report is [`Rapport_IDS_IA.pdf`](Rapport_IDS_IA.pdf), and the project presentation is [`Presentation_IDS_IA.pdf`](Presentation_IDS_IA.pdf). `demo.mp4` is an auxiliary demonstration video and is excluded from Git.

## Main implementation steps

1. **Preprocessing (`data/prepare.py`):** reads source partitions, removes identifier and attack-category columns, maps the binary label, one-hot encodes `proto`, `service`, and `state`, standardizes numeric fields, and saves train/validation/test matrices and a manifest.
2. **Reference models (`models/train_reference.py`, `models/train.py`):** fits a balanced Random Forest and an MLP (128–64–32, ReLU, dropout 0.2, AdamW); selects decision thresholds from validation results while preserving the configured minimum attack recall.
3. **Phase 2 cohort and attack (`attacks/`):** selects baseline-detected supported TCP attacks, exports the attack adapter and constraints, runs CAA, audits bounds/types/immutable fields and three arithmetic relations, then saves row-level outputs and aggregate metrics.
4. **Phase 3 augmentation and defense (`attacks/`, `defenses/train_adversarial.py`):** creates candidates using training rows only, keeps valid changed examples for augmentation, fine-tunes the baseline MLP, and selects the checkpoint using validation performance.
5. **Transfer evaluation (`evaluation/replay_transfer.py`):** applies the saved Phase 2 variants to the defended MLP and records which remain evasive, followed by report plots.

## Important artifacts

- `data/processed/unsw_nb15_binary.npz` and `unsw_nb15_binary_manifest.json` — prepared arrays and preprocessing metadata.
- `artifacts/models/` — preprocessor, Random Forest, baseline MLP, and adversarially fine-tuned MLP.
- `artifacts/runs/` — selected cohorts, CAA adapters, adversarial arrays, and row-level exports.
- `reports/results/` — JSON summaries for model training, evasion, augmentation, and transfer replay.
- `reports/figures/` — plots produced by the evaluation modules.

## Dependencies and environment

The package requires Python `>=3.12,<3.13`. Core dependencies are NumPy, pandas, scikit-learn, joblib, and Matplotlib. The `deep-learning` extra installs PyTorch; the `adversarial` extra installs Adversarial Robustness Toolbox. The attack orchestration scripts also require Git and Docker Desktop to retrieve/build TabularBench. CUDA is used when available; CPU execution may be slower.

## Reproducibility notes

- Random seeds and selected preprocessing/training settings are recorded in manifests and result JSON files.
- Saved models and generated outputs represent the recorded run; rerunning training or stochastic attacks can produce different results depending on software, hardware, and environment.
- The arithmetic checks used by the coherent profile do not demonstrate packet-level or operational network validity.
- Do not interpret evasion rates from the selected cohort as a dataset-wide or real-world attack rate.
