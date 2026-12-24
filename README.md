<p align="center"><img src="docs/orbit.svg" width="100%" alt="ORBIT | Aerial scene classification by Team T19"></p>

<p align="center">
  <a href="https://github.com/Marwansobhy1911/orbit-aerial-classification/releases"><strong>Windows download</strong></a> &nbsp; &middot; &nbsp;
  <a href="docs/Project_Report_T19.pdf"><strong>Read the 18-page report</strong></a> &nbsp; &middot; &nbsp;
  <a href="#team-t19">Team</a> &nbsp; &middot; &nbsp; <a href="#results">Results</a> &nbsp; &middot; &nbsp;
  <a href="docs/training.md">Training guide</a> &nbsp; &middot; &nbsp;
  <a href="https://www.kaggle.com/competitions/fcis-2026-nn-top-view-scene-classification">Kaggle</a>
</p>

# ORBIT | Aerial scene classification

Can a model tell a harbor from a river, or distinguish two neighborhoods by the spacing between buildings? ORBIT classifies overhead images into **11 scene types**. Drop images into the local web app, compare five neural networks' predictions, and export the results to CSV.

| Kaggle public score | Cross-validated accuracy | Best single model | Training images |
| :---: | :---: | :---: | :---: |
| **0.98181** | **98.466%** | **VGG · 97.944%** | **11,476** |

Team T19 built all five architectures from scratch in TensorFlow and Keras for the 2026 Neural Networks course at Ain Shams University. Each architecture trained on five stratified splits, producing 25 checkpoints.

## Run ORBIT on Windows

**[Download ORBIT for Windows x64 · 1.06 GB](https://github.com/Marwansobhy1911/orbit-aerial-classification/releases/download/v1.0.0/ORBIT-v1.0.0-Windows-x64.zip)** &nbsp; · &nbsp; CPU inference &nbsp; · &nbsp; All 25 checkpoints included

1. Download `ORBIT-v1.0.0-Windows-x64.zip` from **Releases**. The GitHub **Code → Download ZIP** archive contains source code only.
2. Extract the entire ZIP into a short, writable folder. Keep `app` and `runtime` next to `ORBIT.exe`.
3. Double-click **ORBIT.exe**. Your default browser opens [the local app](http://127.0.0.1:18766/). Wait for **Models** to show **5/5**.
4. Upload JPG or PNG files, up to 12 MB each. Inspect one prediction or select **Download CSV** for a batch.
5. To shut down the server, open **Models → Advanced settings → Stop local server**.

The unsigned build targets Windows 10/11 x64 with an AVX-capable CPU. Allow about 3.5 GB of free space for the download and extracted files. It bundles Python and the inference libraries. No GPU, training images or Kaggle login is required.

<details>
<summary>Verify the download and troubleshoot startup</summary>

In PowerShell, compare the following output with the hash in `SHA256SUMS.txt` on the release page.

```powershell
Get-FileHash .\ORBIT-v1.0.0-Windows-x64.zip -Algorithm SHA256
```

Initial loading can take over a minute. If the tab does not open, visit the local address above. If startup fails, inspect `app/orbit.err` and `app/orbit-18766.log`. A missing or damaged checkpoint requires extracting a fresh copy.

</details>

## Team T19

**Neural Networks · Faculty of Computer and Information Sciences · Ain Shams University · 2026**

| Member | Responsibility | Contribution |
| --- | --- | --- |
| **Khattab Abdel-Moneim Khattab Mohamed** | Data engineering and shared training | Audited the images, locked the [five stratified splits](src/eda_and_folds.py), built the [input pipeline](src/dataset.py) and [shared trainer](src/train.py), and integrated the final evaluation outputs. |
| **Marwan Sobhy Mohamed Meselhy** | VGG, training recovery and ORBIT | Built and trained [CustomVGG](src/models.py), the strongest single model at **97.94%**. Added [epoch recovery](src/vgg_resume.py), the [interactive GUI](orbit_ui/), [local inference](src/orbit_engine.py), batch export and Windows packaging. |
| **Zeyad Eid Abdel-Razek Abdel-Aal** | ResNet | Built the [residual network](src/models.py), trained all five folds, and delivered checkpoints, logs and predictions. ResNet reached **97.86%** with the smallest spread across folds. |
| **Youssef El-Sayed Mohamed Ahmed** | MultiScaleSE | Developed the [multi-branch CNN with channel attention](src/models.py), trained all five folds and exported predictions. It reached **98.43% on fold 0** and received the largest ensemble weight. |
| **Youssef El-Sayed Hassanein El-Sayed** | ConvNeXt, Hybrid ViT and Kaggle | Implemented [ConvNeXt](src/convnext.py) and [Hybrid ViT](src/hybrid_vit.py), packaged the training outputs and handled the second Kaggle submission, which scored **0.98181**. |
| **Ahmed Eid Awad Ali** | Ensemble evaluation and error analysis | Worked on [error analysis](src/analysis.py), [blend evaluation](src/ensemble_search.py), the [weighted export](src/ensemble.py) and checks on the final submission file. |

The team used the same image IDs, class indices and validation folds across all five architectures. This made it possible to combine predictions for the same image without changing the order of the rows.

### Windows verification

We ran the portable CPU build on **all 1,100 competition test images**. Every label matched both the GPU run and the team's submission CSV. This verifies consistency between implementations. The Kaggle score below measures performance against hidden labels.

| Check | Result |
| --- | --- |
| Inference checkpoints loaded | 25 of 25 |
| Single image | Five model outputs and one blended prediction |
| Six-image batch | Six CSV rows with preserved IDs |
| Windows CPU vs. team CSV | 1,100 of 1,100 labels matched |
| Windows CPU vs. GPU | 1,100 of 1,100 labels matched |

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

For a full competition export, put the official `test.csv` in `app/` and select the 1,100 matching images. ORBIT uses the template to restore the original order. For other batches, keep filenames unique and import IDs as text to preserve leading zeros.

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

### Fold-by-fold results

Each column covers a different validation split. Fold 0 contains 2,296 images, and each of the remaining folds contains 2,295.

| Model | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Std. dev. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| VGG | 98.21% | 98.08% | 97.91% | 98.21% | 97.30% | 0.34 pp |
| ResNet | 98.08% | 97.95% | 97.65% | 98.04% | **97.56%** | **0.21 pp** |
| MultiScaleSE | **98.43%** | **98.21%** | **98.04%** | **98.39%** | 95.95% | 0.94 pp |
| ConvNeXt | 90.94% | 92.68% | 90.89% | 94.12% | 91.15% | 1.26 pp |
| Hybrid ViT | 94.86% | 94.51% | 94.47% | 94.77% | 93.90% | 0.34 pp |

MultiScaleSE led on four splits. Its fifth result brought the overall score below VGG and ResNet. ResNet varied the least between splits, while VGG made the fewest errors overall.

### Where the classifier struggles

![Counts and per-class recall for the fixed-weight ensemble across 11,476 out-of-fold predictions](docs/confusion.svg)

Three patterns account for most of the **170 errors** in the fixed-weight analysis.

- **Residential density.** The classifier swapped dense and medium areas 69 times and medium and sparse areas 34 times. Those 103 cases represent 60.6% of all mistakes. No dense area was labeled sparse or vice versa.
- **Rivers and farmland.** Fifteen river images were classified as farmland. The reverse happened three times. This directional pattern is worth checking on images where fields dominate a narrow waterway.
- **Low recall in the middle category.** The model recognized 943 out of 990 medium residential images. Its 95.25% recall was the lowest among the 11 classes. Baseball fields had the highest recall at 917 out of 919.

### Which blending strategy helped?

| Strategy | Errors on labeled images | What it combines |
| --- | ---: | --- |
| Log-loss optimization | 209 | Weights selected to improve predicted probabilities |
| Arithmetic mean | 195 | Equal contribution to each class score |
| Geometric mean | 188 | Equal contribution in log space |
| **Cross-validated accuracy weighting** | **176** | Nonnegative weights selected for correct top-class decisions |

The loss used to fit a blend matters. Here, optimizing log loss led to 33 more classification errors than fitting the weights directly for accuracy.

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

### Inside the networks

**VGG.** Five stages increase the channel count from 32 to 64, 128, 256 and 512. Each stage uses two 3×3 convolutions, batch normalization, ReLU and max pooling. Global average pooling reduces the final feature map to one number per channel before the dense head. This keeps the classifier smaller than a flattened feature map would.

**ResNet.** A shortcut passes the input of each block forward so the convolutions learn an adjustment. When the number of channels or spatial resolution changes, a 1×1 projection aligns the shapes before addition.

**MultiScaleSE.** Parallel branches inspect local texture, wider context and pooled features. A squeeze-and-excitation gate uses a global summary to scale the channels for each image. The network can therefore emphasize different features for a waterway and a parking lot.

**ConvNeXt.** A stride-4 stem divides the image into patches. Four stages use 64, 128, 256 and 512 channels, with 2, 2, 4 and 2 blocks respectively. Depthwise 7×7 filters mix nearby spatial positions. Layer normalization and GELU appear throughout the blocks.

**Hybrid ViT.** A convolutional stem turns a 256×256 image into 16×16 spatial locations. Each of the 256 tokens carries 128 features and a learned position embedding. Three four-head attention blocks connect distant locations before global pooling and classification.

### Worked example

Suppose the five networks assign the following probabilities to **harbor** for a single image. The numbers here illustrate the calculation.

| VGG | ResNet | MultiScaleSE | ConvNeXt | Hybrid ViT |
| ---: | ---: | ---: | ---: | ---: |
| 0.90 | 0.80 | 0.95 | 0.60 | 0.70 |

Using the rounded model weights in the table, ORBIT computes the harbor score as

```text
0.2420 × 0.90 + 0.2659 × 0.80 + 0.3107 × 0.95
+ 0.1038 × 0.60 + 0.0776 × 0.70 = 0.842285
```

ORBIT repeats the same calculation for all 11 classes. The class with the highest score becomes the CSV label. The model agreement count is shown separately, so a split vote is visible even when the blended score is high.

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

Earth textures by [Solar System Scope](https://www.solarsystemscope.com/textures/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adapted for web rendering, lighting and projection.
