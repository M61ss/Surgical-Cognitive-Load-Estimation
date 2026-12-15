# Surgical Cognitive Load Estimation

**Can AI read your mental bandwidth?** Pupils involuntarily dilate under mental effort, a reaction known as the *Task-Evoked Pupillary Response* (TEPR). This project uses infrared eye images, like those captured by AR glasses, to turn pupil dynamics into a measure of **cognitive load**.

The work covers three tasks:

- **Segmentation** of the eye regions with a UNet (OpenEDS)
- **Classification** of low vs. high cognitive load from pupil signals or eye videos, with LSTM, Transformer and MIL models (IREye4Task)
- **Regression** of the perceived workload (NASA-TLX) from pupil statistics (COLET)

The long-term goal is safer, human-in-the-loop surgical systems that adapt to the surgeon's mental state.

## Contents

- [Requirements](#requirements)
- [Dataset paths](#dataset-paths)
- [Data preparation](#data-preparation)
- [IREye4Task dataset](#ireye4task-dataset)
- [Running the scripts](#running-the-scripts)
- [Notebooks](#notebooks)
- [Troubleshooting](#troubleshooting)

## Requirements

- Python 3.9 or later
- A CUDA-capable GPU (recommended; the scripts fall back to the CPU automatically)
- A [Weights & Biases](https://wandb.ai) account: every training script logs its runs there
- MATLAB, only to run `datasets/colet-dumper.m`

Install the Python dependencies:

```bash
pip install torch torchvision torchcodec monai wandb scikit-learn pandas numpy opencv-python joblib tyro
```

To use the notebooks, also install:

```bash
pip install jupyter matplotlib
```

Then log in to Weights & Biases once:

```bash
wandb login
```

## Dataset paths

The dataset paths are hard-coded. Before running anything, edit them to point to your local copies:

| Dataset | File | Variable |
|---------|------|----------|
| OpenEDS | `datasets/openeds.py` | `data_dir` |
| IREye4Task | `utilities/video2frame.py` | `data_dir` |
| IREye4Task | `datasets/ireye4task.py` | `DATASET_DIR` |
| COLET | `datasets/colet.py` | `colet_path` |

## Data preparation

Two datasets need a preprocessing step before training.

**IREye4Task**: extract the frames from the `.mp4` videos. For each video, the script creates a folder with the same name, containing the frames as `frame_XXXXXX.jpg`:

```bash
python3 -m utilities.video2frame
```

**COLET**: run `datasets/colet-dumper.m` in MATLAB from the folder containing `data_v3.mat`. It exports the data to CSV files (`subject_info.csv`, `gaze_dataset.csv`, `pupil_dataset.csv`, `blinks_dataset.csv`, `annotation_dataset.csv`). Move them into the folder set as `colet_path`.

## IREye4Task dataset

`datasets/ireye4task.py` has one dataset, `IREye4Task`. It cuts each task (trial, block or action, set by `group_by`) into windows of `num_frames` frames, and returns `(x, label)`:

| `modality` | `mil=False`: one window | `mil=True`: all the windows of a task (MIL bag) |
|------------|-------------------------|-------------------------------------------------|
| `'pupil'` | `(T, F)`: the `pupil_features` chosen among pupil x, y, diameter | `(K, T, F)` |
| `'video'` | `(C, T, H, W)` | `(K, C, T, H, W)` |

Resizing, augmentation and normalization of the video are a `transform` passed by the training script. For leave-one-subject-out, `loso(subjects, **dataset_args)` yields `(test_subject, train, val, test)` for every fold, with the next subject as validation; the annotations are read once and cached (see `classification/rnn/loso_train.py`).

## Running the scripts

Run all commands from the root of the repository, launching each script as a module:

| Task | Model | Dataset | Command |
|------|-------|---------|---------|
| Segmentation | UNet | OpenEDS | `python3 -m segmentation.unet.train` |
| Classification | LSTM | IREye4Task | `python3 -m classification.rnn.train` |
| Classification | LSTM, leave-one-subject-out | IREye4Task | `python3 -m classification.rnn.loso_train` |
| Classification | MIL (LSTM or Transformer encoder) | IREye4Task | `python3 -m classification.mil.train` |
| Classification | MIL (LSTM or Transformer encoder), leave-one-subject-out | IREye4Task | `python3 -m classification.mil.loso_train` |
| Classification | Transformer | IREye4Task | `python3 -m classification.transformer.train` |
| Classification | Transformer, leave-one-subject-out | IREye4Task | `python3 -m classification.transformer.loso_train` |
| Regression | k-NN regressor | COLET | `python3 -m regressor.regressor` |

The hyperparameters are the fields of the `Config` dataclass at the beginning of each training script. Its values are the defaults; any of them can be changed from the command line, e.g.:

```bash
python3 -m classification.rnn.loso_train --hidden-dim 32 --pupil-features diameter
python3 -m classification.mil.train --encoder transformer --mil-mode average
python3 -m classification.rnn.loso_train --help    # all the options with their defaults
```

The arguments are read when the job is submitted, so with `sbatch` pass them to the job script (`srun python3 -u -m ... "$@"`) instead of editing the `Config` defaults: a job that is still waiting in the queue reads the Python files only when it starts.

> [!NOTE]
> The regressor saves the trained model to `regressor/weights/cload.pkl`. Create the folder before running the script:
>
> ```bash
> mkdir -p regressor/weights
> ```

## Notebooks

| Notebook | Purpose |
|----------|---------|
| `datasets/openeds-explorer.ipynb` | Exploration of the OpenEDS dataset |
| `datasets/ireye-explorer.ipynb` | Exploration of the IREye4Task dataset and of its samples for a training configuration |
| `datasets/colet-explorer.ipynb` | Exploration of the COLET dataset |
| `segmentation/unet/plots.ipynb` | Plots of the UNet results |

## Troubleshooting

If the Hugging Face `datasets` package is installed in the same environment, Python may import it instead of the local `datasets` folder. In that case, run the scripts in an environment without it, or uninstall it:

```bash
pip uninstall datasets
```
