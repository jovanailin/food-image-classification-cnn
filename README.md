# Food image classification with convolutional neural networks

How much better does a network pre-trained on ImageNet classify photos of food than a CNN
trained from scratch? I compare a simple CNN and a deeper CNN, both trained from scratch,
with VGG16 transfer learning (pre-trained on ImageNet, frozen, with a new head), on two
tasks: sushi vs cheesecake and ten food classes. Everything is in PyTorch.

The models and training setup come from my bachelor thesis in applied mathematics,
*Application of convolutional neural networks in image classification* (2025, in Serbian).

- Blog post: [Food image classification: CNN from scratch vs VGG16](https://jovanailin.github.io/posts/research/02-cnn-image-classification/)
- Guided tour with figures: [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb)
- Precision, recall, F1 and training times: [reports/results.md](reports/results.md)

## Main findings

Validation accuracy after the last epoch, one run per model (seed 123):

| Model | Sushi vs cheesecake | Ten foods |
|---|---|---|
| Simple CNN | 68.3% | 43.6% |
| Deeper CNN | 83.5% | 51.5% |
| VGG16 transfer | 95.8% | 85.2% |

- Always predicting the largest class (hot dog) would be right 15.7% of the time on ten
  foods, and 50% on sushi vs cheesecake.
- The CNNs trained from scratch overfit: training accuracy climbs to 91-100% while
  validation loss starts rising after a few epochs. Augmentation helps the simple CNN most
  (binary accuracy 68.3% to 75.0%).
- Over five seeds the deeper CNN's binary accuracy ranges from 75.5% to 83.5%, VGG16's only
  from 95.0% to 96.3%.

## Run it

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,notebook]"

pytest                                            # 47 tests, about 20 seconds
python -m food_cnn.download                       # 1.8 GB download, 548 MB extracted
python -m food_cnn.experiment --task binary       # 3 models, 10 epochs
python -m food_cnn.experiment --task multiclass   # 3 models, 20 epochs
python -m food_cnn.report                         # reports/results.md and reports/figures/
jupyter notebook notebooks/walkthrough.ipynb
```

On an Apple M4 (`mps` backend) the two experiments take about 5 and 10 minutes. `--device`
picks `cpu`, `mps` or `cuda`. On a CPU only, start with a subset:
`python -m food_cnn.experiment --task binary --max-per-class 200 --epochs 3`.

## Layout

```
src/food_cnn/                  package: data, models, training, evaluation, command line tools
tests/                         pytest suite
notebooks/walkthrough.ipynb    step by step run, with outputs
reports/results.md             results tables
reports/figures/               comparison figures
reports/runs/<task>/<model>/   history, metrics, validation predictions and figures of every run
data/README.md                 where the images come from and how they are prepared
pyproject.toml                 package and dependencies
```

## Data and reference

The images come from the Kaggle
[Food Image Classification Dataset](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset):
ten of its 34 categories, 9,898 images. They are not stored in the repository;
[data/README.md](data/README.md) describes the download and the preparation.

VGG16: Karen Simonyan and Andrew Zisserman, *Very Deep Convolutional Networks for
Large-Scale Image Recognition*, ICLR 2015.
