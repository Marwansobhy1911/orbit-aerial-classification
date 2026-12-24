<p align="center"><img src="docs/orbit.svg" width="100%" alt="ORBIT | Aerial scene classification by Team T19"></p>

<p align="center">
  <a href="https://github.com/Marwansobhy1911/orbit-aerial-classification/releases"><strong>Releases</strong></a> &nbsp; &middot; &nbsp;
  <a href="docs/Project_Report_T19.pdf"><strong>Read the 18-page report</strong></a> &nbsp; &middot; &nbsp;
  <a href="#results">Results</a> &nbsp; &middot; &nbsp;
  <a href="docs/training.md">Training guide</a> &nbsp; &middot; &nbsp;
  <a href="https://www.kaggle.com/competitions/fcis-2026-nn-top-view-scene-classification">Kaggle</a>
</p>

# ORBIT | Aerial scene classification

Can a model tell a harbor from a river, or distinguish two neighborhoods by the spacing between buildings? ORBIT classifies overhead images into **11 scene types**. Drop images into the local web app, compare five neural networks' predictions, and export the results to CSV.

| Kaggle public score | Cross-validated accuracy | Best single model | Training images |
| :---: | :---: | :---: | :---: |
| **0.98181** | **98.466%** | **VGG · 97.944%** | **11,476** |

Team T19 built all five architectures from scratch in TensorFlow and Keras for the 2026 Neural Networks course at Ain Shams University. Each architecture trained on five stratified splits, producing 25 checkpoints.

## What the app shows

| Single image | Batch of images |
| --- | --- |
| Predicted scene, confidence and class probabilities | One result per image with a downloadable CSV |
| Individual model choices and agreement count | Filename stems preserved as image IDs |
| Interactive globe and model readiness panel | Local processing with no automatic submission |

**Example CSV** from a six-image check, with the first three rows shown.

```csv
image_id,label
7a0eea445237,harbor
4c3fe94fc4a9,beach
f42050e83730,farmland
```

For a full competition export, put the official `test.csv` beside `orbit.py` and select the 1,100 matching images. ORBIT uses the template to restore the original order. For other batches, keep filenames unique and import IDs as text to preserve leading zeros.

> **Scope.** ORBIT assigns one scene to the whole image. It cannot draw object boundaries or reject unfamiliar inputs. A ground-level photo can still receive a confident prediction.

## Results

The weighted blend made **60 fewer errors than VGG** on the same 11,476 images. It also corrected a net 19 errors compared with equal averaging.

| Evaluation | Correct | Errors | Accuracy |
| --- | ---: | ---: | ---: |
| VGG, best individual network | 11,240 | 236 | 97.944% |
| Five networks, equal weights | 11,281 | 195 | 98.301% |
| **Five networks, cross-validated weights** | **11,300** | **176** | **98.466%** |

![Comparison of out-of-fold accuracy and error counts](docs/model_comparison.png)

**Kaggle.** The team's public score rose from **0.97818** to **0.98181** over two submissions. The [technical report](docs/Project_Report_T19.pdf) records rank **57** at the time of reporting. Kaggle scored a public subset of the test data. The table above uses labeled training images held out during validation.

**Where errors remain.** Dense and medium residential neighborhoods accounted for 69 of 170 mistakes when the final fixed weights were applied to the full out-of-fold predictions. These scenes share rooftops and streets, leaving building density as an important distinction.

<details>
<summary>Why the report also shows 98.519%</summary>

For each architecture, every training image receives an out-of-fold prediction from a network trained without that image. A second five-fold split evaluates the weight search. Weights are fitted on four partitions and scored on the fifth, producing the **98.466%** estimate.

Averaging the five weight vectors gives one fixed blend for inference. Applying it back to all the rows involved in weight fitting yields **98.519%**. That figure describes the fit on those rows and is less useful for estimating performance on new images.

The four-model experiment without Hybrid ViT reached 98.484%, two fewer errors than the five-model run. ORBIT retains the five-model configuration used for the competition.

</details>

## How a prediction is made

```mermaid
flowchart LR
    I["256 × 256 RGB"] --> V["VGG"]
    I --> R["ResNet"]
    I --> M["MultiScaleSE"]
    I --> C["ConvNeXt"]
    I --> T["Hybrid ViT"]
    V & R & M & C & T --> F["Average 5 folds per model"]
    F --> B["Weighted sum of 11 class probabilities"]
    B --> L["Top class + CSV"]
```

| Architecture | Main design choice | Parameters | OOF accuracy | Weight |
| --- | --- | ---: | ---: | ---: |
| [VGG](src/models.py) | Five stacks of paired 3×3 convolutions and global average pooling | 4,853,099 | **97.94%** | 24.20% |
| [ResNet](src/models.py) | Residual blocks with shortcut projections | 11,221,195 | 97.86% | 26.59% |
| [MultiScaleSE](src/models.py) | Parallel receptive fields and channel attention | 5,907,567 | 97.80% | **31.07%** |
| [Hybrid ViT](src/hybrid_vit.py) | Convolutional features followed by token attention | 723,179 | 94.50% | 7.76% |
| [ConvNeXt](src/convnext.py) | Large depthwise kernels and layer normalization | 7,460,043 | 91.96% | 10.38% |

VGG had the highest individual accuracy. MultiScaleSE received the largest weight because the [weight search](src/ensemble_search.py) evaluated how the probability vectors worked together. A weight is a share of the blend, not a model's share of correct answers.

<details>
<summary>Dataset, training recipe and learning curves</summary>

The dataset contains 11,476 labeled images and 1,100 test images. Each image is processed as 256 × 256 RGB. The class order is shared across training, evaluation and inference.

| Class index | Label | Class index | Label |
| ---: | --- | ---: | --- |
| 0 | Baseball field | 6 | Medium residential |
| 1 | Beach | 7 | Parking lot |
| 2 | Dense residential | 8 | River |
| 3 | Farmland | 9 | Sparse residential |
| 4 | Forest | 10 | Storage tanks |
| 5 | Harbor | | |

The training pipeline uses stratified folds with seed 42, rotations in 90-degree steps, flips and color augmentation. The shared trainer supports AdamW, three warmup epochs, cosine decay, label smoothing and mixed precision. VGG also supports recovery from a completed epoch.

![Training and validation curves across five folds](docs/learning_curves.png)
</details>

## Develop and reproduce

**[Training and checkpoint guide](docs/training.md)** covers the data layout, five training commands, weight search and CSV generation. The source checkout opens in preview mode until the required local files are present.

```bash
git clone https://github.com/Marwansobhy1911/orbit-aerial-classification.git
cd orbit-aerial-classification
python orbit.py --open
```

With Python 3.10 in an activated virtual environment, run these checks from the repository root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python src/train.py --model vgg --smoke-test --batch-size 1
```

| Project area | Entry points |
| --- | --- |
| Dataset and fold assignments | [Data audit](src/eda_and_folds.py) · [Input pipeline](src/dataset.py) |
| Models and training | [Registry](src/models.py) · [Trainer](src/train.py) · [VGG recovery](src/vgg_resume.py) |
| Ensemble and analysis | [Fixed blend](src/ensemble.py) · [Weight search](src/ensemble_search.py) · [Error analysis](src/analysis.py) |
| Browser application | [Local server](orbit.py) · [Inference engine](src/orbit_engine.py) · [Interface](orbit_ui/) |
| Verification | [Tests](tests/) · [Report figures](src/make_report_plots.py) |

## Project report and credits

**[Open the technical report · PDF, 18 pages](docs/Project_Report_T19.pdf)**

- Pages 3–6 cover the data audit, validation splits and optimization.
- Pages 7–14 compare architectures, learning curves, ensemble strategies and errors.
- Pages 15–18 cover Kaggle results, deployment checks and team responsibilities.

**Team T19** · Neural Networks · Faculty of Computer and Information Sciences, Ain Shams University · 2026

Marwan Sobhy Mohamed Meselhy · Youssef El-Sayed Hassanein El-Sayed · Zeyad Eid Abdel-Razek Abdel-Aal · Khattab Abdel-Moneim Khattab Mohamed · Ahmed Eid Awad Ali · Youssef El-Sayed Mohamed Ahmed

Earth textures by [Solar System Scope](https://www.solarsystemscope.com/textures/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adapted for web rendering, lighting and projection.
