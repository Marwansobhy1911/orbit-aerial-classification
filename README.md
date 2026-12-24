<p align="center"><img src="docs/orbit.svg" width="100%" alt="ORBIT | Aerial scene classification"></p>

<p align="center">
  <a href="#results">Results</a> &nbsp; / &nbsp;
  <a href="#local-web-app">Local web app</a> &nbsp; / &nbsp;
  <a href="docs/training.md">Training guide</a> &nbsp; / &nbsp;
  <a href="https://www.kaggle.com/competitions/fcis-2026-nn-top-view-scene-classification">Kaggle competition</a>
</p>

# ORBIT | Aerial scene classification

ORBIT assigns one of 11 scene labels to an overhead image. Drop a batch of photos into the local web app, inspect how each network voted, and export the predictions as a CSV. The five networks were trained from scratch on **11,476 labeled images**.

| Kaggle public score | Cross-validated blend accuracy | Best single model |
| :---: | :---: | :---: |
| **0.98181** | **98.466%** | **VGG &middot; 97.944%** |

## Results

The weighted ensemble made **60 fewer mistakes** than VGG on the same 11,476 labeled images. Equal averaging made 195 errors, while fitting the blend weights on separate folds brought the count down to 176.

![Accuracy and error counts for individual models and both ensembles](docs/model_comparison.png)

| Architecture | Parameters | Out-of-fold accuracy | Blend weight |
| :--- | ---: | ---: | ---: |
| [VGG](src/models.py) | 4,853,099 | **97.94%** | 24.20% |
| [ResNet](src/models.py) | 11,221,195 | 97.86% | 26.59% |
| [MultiScaleSE](src/models.py) | 5,907,567 | 97.80% | **31.07%** |
| [Hybrid ViT](src/hybrid_vit.py) | 723,179 | 94.50% | 7.76% |
| [ConvNeXt](src/convnext.py) | 7,460,043 | 91.96% | 10.38% |

**How the blend works.** Each network sees a 256 x 256 RGB image and returns 11 probabilities. ORBIT averages the five fold predictions for each architecture, combines those five vectors using the weights above, and selects the highest-scoring class. A model's weight describes its share of the blend. It does not measure how many correct answers it contributed.

<details>
<summary>Evaluation protocol, limitations and learning curves</summary>

Each image received its out-of-fold prediction from a network trained without that image. A second stratified five-fold split of these predictions evaluated the weight search. The search fitted weights on four partitions and scored the remaining one, yielding 11,300 correct predictions.

Applying the mean weights back to all the same rows produced 98.519%. This is a descriptive fit. Of its 170 mistakes, 69 were swaps between dense and medium residential areas. A separate four-model experiment without Hybrid ViT reached 98.484% in cross-validation. The app preserves the five-model competition configuration.

The public score comes from the Team T19 project report, page 15. It reflects Kaggle's public leaderboard at the time of reporting. Local cross-validation uses the labeled training set.

![Training and validation accuracy by architecture](docs/learning_curves.png)
</details>

## Local web app

**Preview the interface** with Python 3.10. No model downloads are required to explore the rotating globe and setup panel.

```bash
git clone https://github.com/Marwansobhy1911/orbit-aerial-classification.git
cd orbit-aerial-classification
python orbit.py --open
```

The [local server](orbit.py) opens at [127.0.0.1:8766](http://127.0.0.1:8766/). Keep the terminal open while using the app. Press Ctrl+C to stop it.

**Enable predictions** by following the [training and checkpoint guide](docs/training.md). The repository includes the [interface](orbit_ui/) and [inference engine](src/orbit_engine.py). Images, checkpoints and validation predictions stay local.

- Upload one or more JPG or PNG files, up to 12 MB each.
- Open **Models** to check how many folds passed verification. The full setup uses 25 checkpoints.
- Export custom predictions or a competition CSV with `image_id,label` in test order. The app does not submit files to Kaggle.

<details>
<summary>View the model panel with 25 verified checkpoints</summary>

![ORBIT showing five verified folds for each architecture](docs/models.png)

The local run pictured here used an alternate set of ConvNeXt checkpoints. The panel flags this difference so results can be traced to the correct run.
</details>

## Development

After [installing the dependencies](docs/training.md), run the local tests and a two-batch VGG training check.

```bash
python -m unittest discover -s tests
python src/train.py --model vgg --smoke-test --batch-size 1
```

## Credits

**Team T19** &middot; Neural Networks, Faculty of Computer and Information Sciences, Ain Shams University, 2026.

Earth textures by [Solar System Scope](https://www.solarsystemscope.com/textures/) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), adapted for web rendering, lighting and projection.
