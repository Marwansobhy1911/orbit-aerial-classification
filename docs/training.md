# Training and checkpoint guide

[Back to ORBIT](../README.md)

## Environment

Use Python 3.10 and run commands from the repository root. The training code targets TensorFlow 2.10.1. Use a compatible CUDA and cuDNN installation for GPU acceleration. CPU execution is sufficient for the smoke test.

```bash
python -m venv .venv
```

Activate with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```bash
python -m pip install -r requirements.txt
python src/train.py --model vgg --smoke-test --batch-size 1
```

On a clean checkout the smoke test uses synthetic inputs. It writes only to `outputs/_smoke_test/` and checks checkpoint loading and prediction shapes.

## Prepare the data

Obtain the [competition files](https://www.kaggle.com/competitions/fcis-2026-nn-top-view-scene-classification/data) through your own authorized account. Keep the original IDs and capitalization.

```text
Data/                   11,476 labeled JPG images
test/                    1,100 test JPG images
labels.csv              image_id, label
test.csv                image_id in competition order
sample_submission.csv   expected CSV format
```

Run `python src/eda_and_folds.py` once. Review the missing and corrupt file counts before training. The script writes `outputs/folds.csv` using a stratified split with seed 42. Keep this file and the image order fixed across all five runs.

## Train the networks

These commands are a starting configuration. Individual experiments may use different hyperparameters and hardware.

```bash
python src/train.py --model vgg --dropout 0.35 --resume --resume-epochs
python src/train.py --model resnet
python src/train.py --model multiscale_se
python src/train.py --model convnext
python src/train.py --model hybrid_vit
```

Each command trains folds 0 through 4. Repeat the same VGG command to resume saved epoch progress. Use `--no-cache` if memory is limited. See `python src/train.py --help` for batch size, augmentation and precision options.

## Evaluate and export

| Command | Purpose |
| --- | --- |
| `python src/ensemble_search.py` | Compare blending strategies and write the selected predictions to `outputs/submission.csv` |
| `python src/ensemble.py` | Apply the report's fixed weights to the five test arrays and write `outputs/submission_weighted.csv` |
| `python src/make_report_plots.py` | Generate figures from local logs and out-of-fold predictions |

The weight search operates on saved predictions. It does not change the fixed coefficients in the app. If you retrain, compare the new validation results before replacing the coefficients in both `src/ensemble.py` and `src/orbit_engine.py`.

## Run inference

Start `python orbit.py --open` after training. To reuse an existing run, restore the following matching files alongside the original data.

```text
outputs/
  folds.csv
  weights/<model>_fold<0-4>.weights.h5
  oof_preds/<model>.npy
  test_preds/<model>.npy
```

Use the model keys shown in the training commands. The app checks six images per fold against saved out-of-fold vectors. Keep the training JPGs in `Data/` for this check. The test arrays are only needed for offline ensemble scripts. An optional local `src/orbit_convnext.json` can identify alternate ConvNeXt checkpoints from the original team setup. Fresh training runs use their own out-of-fold references.

Without a fold file, ORBIT runs in preview mode. Inference needs at least one verified fold for every architecture. Check for **5/5 folds** in each row before comparing a full run with the report. Only use trusted local checkpoints and caches.
