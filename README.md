# Food image classification with convolutional neural networks

This repository holds the code of my bachelor thesis in applied mathematics, *Application of
convolutional neural networks in image classification* (2025, written in Serbian). It trains
three kinds of model on photos of food and compares them:

- a **simple CNN** with two convolutional layers, trained from scratch,
- a **deeper CNN** with more layers and regularisation, trained from scratch,
- **VGG16 transfer learning**: a network pre-trained on ImageNet, frozen, with a new head.

There are two tasks: **sushi vs cheesecake** (binary) and **ten food classes** (multiclass).
The thesis ran the experiments in TensorFlow/Keras on Google Colab. This repository implements
the same models in PyTorch as a tested package, reruns the experiments, and puts the numbers
next to the ones in the thesis.

For a guided tour with figures, open [notebooks/walkthrough.ipynb](notebooks/walkthrough.ipynb).

## The data

The images come from the Kaggle
[Food Image Classification Dataset](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset).
Ten of its 34 categories are used: hot dog, sandwich, donut, fries, ice cream, cheesecake,
sushi, burger, pizza and samosa, 9,898 images in total. The binary task uses the 1,000 sushi
and 1,000 cheesecake images. The classes of the multiclass task are not balanced: from 1,548
hot dogs down to 244 samosas.

Every image is resized to a square, 224 x 224 pixels for the binary task and 128 x 128 for the
multiclass task, and every class is split 80/20 into training and validation images. The data
is not in the repository; `python -m food_cnn.download` fetches it, or the Kaggle command line
tool with your own API token (see [data/README.md](data/README.md)).

## How a CNN classifies an image

A colour image is a 3 x H x W array of numbers. A **convolutional layer** slides small filters
(here 3 x 3) over it. At every position a filter multiplies the pixels under it by its weights
and adds them up:

    out[i, j] = b + sum over channels c, rows u, columns v of  x[c, i+u, j+v] * w[c, u, v]

The same weights are used at every position, so a filter that responds to an edge or a texture
finds it anywhere in the image, and a layer of 32 filters on a colour image has only
32 x (3 x 3 x 3 + 1) = 896 parameters. Each filter produces one **feature map**. A ReLU,
f(z) = max(0, z), follows every convolution. **Max pooling** keeps the largest value of every
2 x 2 block, which halves the height and width. After a few convolution and pooling blocks the
feature maps are flattened into one vector and passed to **dense layers**.

The last layer turns the scores into probabilities: a sigmoid, 1 / (1 + e^-z), for the binary
task and a softmax, e^z_k / sum_j e^z_j, over ten classes for the multiclass task. Training
minimises the **cross-entropy** between the predicted probabilities and the true labels,

    binary:      L = -(1/N) sum_i [ y_i log p_i + (1 - y_i) log(1 - p_i) ]
    multiclass:  L = -(1/N) sum_i log p_i,y_i

with the **Adam** optimiser on batches of 32 images. Adam is gradient descent with a step size
adapted to every parameter, from running averages of its gradients and squared gradients.
**Dropout** sets a random fraction p of a layer's outputs to zero in each training step (p = 0.5
or 0.2 here), and **batch normalisation** rescales a layer's outputs to mean 0 and variance 1
within each batch; both make it harder for the network to memorise the training images.

**Transfer learning** reuses the 13 convolutional layers of VGG16, trained on the 1.3 million
images of ImageNet. They are frozen, and only a new head (flatten, a dense layer of 256,
dropout, the output layer) is trained on the food images.

`food_cnn/ops.py` writes the convolution, pooling, activations and losses out in NumPy, and the
tests check them against PyTorch. `food_cnn/transforms.py` does the same for the image
transformations described in the thesis (bilinear resizing, rotation, reflection, shear and
general affine maps, erosion and dilation, Gaussian blur, grayscale).

## The models

The layer sizes follow the Keras model summaries printed in the thesis, and the number of
trainable parameters matches them exactly (checked in `tests/test_models.py`).

| | Binary task (224 x 224) | Multiclass task (128 x 128) |
|---|---|---|
| **Model 1: simple CNN** | conv 32, pool, conv 64, pool, dense 128, output. 23,907,521 parameters | the same. 7,393,610 parameters |
| **Model 2: deeper CNN** | 3 blocks of two 'same' convolutions (32, 64, 128 filters) + pool, dense 256, dropout 0.5. 25,977,633 parameters | 2 blocks of conv + batch norm + pool (32, 64), dense 128 + batch norm, dropout 0.2. 8,409,866 parameters |
| **Model 3: VGG16 transfer** | frozen VGG16 base, flatten, dense 256, dropout 0.5, output. 6,423,041 trainable parameters | the same head with ten outputs. 2,099,978 trainable parameters |

Training follows the thesis experiments: Adam with learning rate 0.001 for Model 1 and 0.0001
for Model 2 and VGG16, batches of 32, 10 epochs for the binary task and 20 for the multiclass
task, and the model after the last epoch is evaluated. The one deliberate difference is the
input scaling, explained under the results. Nearly all parameters of the two CNNs trained from
scratch sit in their first dense layer: in Model 1 of the binary task, 23.9 of its 23.9 million.

## Results

Validation accuracy and ROC AUC on the 20% validation split, after the last epoch. The thesis
columns are the results reported in the thesis: accuracy is computed from the confusion matrices
printed there (it equals the final validation accuracy in the thesis training logs), AUC is read
from its ROC figures, and for the multiclass task it is the mean of the ten per-class AUCs. The
"here" columns are from the runs in `reports/runs/`, one run per model with seed 123. Both sides
use a 20% validation split, but not the same images.

**Binary task: sushi vs cheesecake** (400 validation images)

| Model | Accuracy, thesis | Accuracy, here | AUC, thesis | AUC, here |
|---|---|---|---|---|
| Model 1: simple CNN | 65.3% | 68.3% | 0.69 | 0.75 |
| Model 2: deeper CNN | 74.3% | 83.5% | 0.85 | 0.90 |
| Model 3: VGG16 transfer | 91.3% | **95.8%** | 0.97 | **0.99** |

**Multiclass task: ten foods** (1,979 validation images in the thesis, 1,980 here)

| Model | Accuracy, thesis | Accuracy, here | Mean AUC, thesis | Mean AUC, here |
|---|---|---|---|---|
| Model 1: simple CNN | 27.1% | 43.6% | 0.61 | 0.80 |
| Model 2: deeper CNN | 53.0% | 51.5% | 0.87 | 0.86 |
| Model 3: VGG16 transfer | 78.8% | **85.2%** | 0.97 | **0.99** |

Always predicting the largest class (hot dog) would be right 15.7% of the time in the multiclass
task, and 50% in the binary task. Precision, recall, F1 and training times are in
[reports/results.md](reports/results.md); the figures are in [reports/figures/](reports/figures/).

![Validation accuracy per model, thesis and this repository](reports/figures/accuracy_comparison.png)

What the numbers say:

- **The ranking is the same as in the thesis.** Transfer learning wins by a wide margin in both
  tasks, Model 2 comes second and Model 1 last. VGG16 gets 95.8% on sushi vs cheesecake and
  85.2% on ten classes while training only its head.
- **The CNNs trained from scratch overfit.** Their training accuracy climbs to 91-100% while
  validation loss starts rising after a few epochs
  ([binary_curves.png](reports/figures/binary_curves.png)). With 1,600 training photos and 24 to
  26 million weights, almost all of them in the first dense layer, they memorise the photos.
- **The classes that VGG16 confuses** are the ones a person might confuse too: cheesecake and
  sushi, sandwich and hot dog, ice cream and cheesecake
  ([multiclass_confusion.png](reports/figures/multiclass_confusion.png)).

### Why some numbers differ from the thesis

The largest gaps are multiclass Model 1 (27.1% in the thesis, 43.6% here) and binary Model 2
(74.3% and 83.5%, or 81.2% averaged over five seeds; see below). The main cause is the scale of
the input. In the thesis experiments the images were loaded with Keras'
`image_dataset_from_directory`, which returns pixel values from 0 to 255. Only two models
changed that: multiclass Model 2 starts with a `Rescaling(1/255)`
layer, and multiclass VGG16 applies VGG16's `preprocess_input`. The other four models, both
CNNs of the binary task, binary VGG16 and multiclass Model 1, received values from 0 to 255
(`thesis.INPUT_SCALING`).

The thesis figures show the effect. In its first epoch, Model 1 has a mean training loss of
about 239 in the binary task and 31 in the multiclass task. A network that guesses has a
cross-entropy of ln 2 = 0.69 (binary) or ln 10 = 2.3 (ten classes), and my first epochs, on
pixels from 0 to 1, average 0.93 and 1.90. With inputs 255 times larger, the first layer's
outputs are hundreds of times too large and the first updates overshoot.

This repository scales every input. `--raw-pixels` gives the CNNs trained from scratch the
values from 0 to 255 instead, so the thesis setting can be rerun:

| Run | First-epoch training loss | Accuracy | AUC |
|---|---|---|---|
| Multiclass Model 1, pixels 0-1 | 1.90 | 43.6% | 0.80 |
| Multiclass Model 1, pixels 0-255 | 22.0 | 30.6% | 0.66 |
| Multiclass Model 1, thesis (pixels 0-255) | about 31 | 27.1% | 0.61 |
| Binary Model 2, pixels 0-1 | 0.67 | 83.5% | 0.90 |
| Binary Model 2, pixels 0-255 | 3.52 | 76.8% | 0.87 |
| Binary Model 2, thesis (pixels 0-255) | about 7 | 74.3% | 0.85 |
| Binary Model 1, pixels 0-1 | 0.93 | 68.3% | 0.75 |
| Binary Model 1, pixels 0-255 | 178 | 56.3% | 0.64 |
| Binary Model 1, thesis (pixels 0-255) | about 239 | 65.3% | 0.69 |

With unscaled pixels, multiclass Model 1 and binary Model 2 land within 3.5 points of the
thesis. Multiclass Model 2, the one CNN that rescaled its input in the thesis, agrees without
any change (53.0% and 51.5%). Binary Model 1 does not fit as neatly: on unscaled pixels its
validation accuracy stays near the thesis' 65% for most epochs, then drops to 56.3% in the last
one ([input_scaling.png](reports/figures/input_scaling.png)).

The VGG16 numbers are 4.5 (binary) and 6.4 (multiclass) points higher here. The pre-trained weights are not the same
file: the torchvision weights used here expect each colour channel standardised with the
ImageNet mean and standard deviation, the Keras weights expect BGR channels with the ImageNet
mean subtracted. In the binary thesis experiment VGG16 received the raw pixels without either
kind of preprocessing.

### How much one run varies

Every number above is one training run. The binary task was trained four more times with other
seeds (`--train-seed 1` to `4`), which change the starting weights, the batch order and the
dropout masks, but not the data:

| Binary task | Accuracy over 5 seeds | Mean | Thesis |
|---|---|---|---|
| Model 1: simple CNN | 68.3% to 73.8% | 71.0% | 65.3% |
| Model 2: deeper CNN | 75.5% to 83.5% | 81.2% | 74.3% |
| Model 3: VGG16 transfer | 95.0% to 96.3% | 95.6% | 91.3% |

![Accuracy of five training runs per model, binary task](reports/figures/binary_seed_spread.png)

Model 2 moves by 8 points from one seed to another, and the run in the tables above (seed 123)
ties for its best. A difference of a few points between two runs of a CNN trained from scratch says
little. VGG16, which trains only its head, moves by about one point.

Other differences, all small: PyTorch instead of Keras, and a stratified split instead of Keras'
random file split, so the validation images are not the same. The validation set is the only
held-out set, as in the thesis. No model or epoch was chosen by looking at it (every model is
scored after its last epoch), but the comparison of architectures is made on it, so the numbers
are a slightly optimistic estimate for new photos.

### Data augmentation

The thesis describes the transformations used when training CNNs (rotation, reflection, shear and
others), but its experiments train on the resized photos only. `--augment` applies random
transformations to the CNNs trained from scratch: every training photo is randomly
flipped, rotated by up to 20°, shifted, zoomed and sheared in every epoch, so the network never
sees exactly the same pixels twice.

| Binary task | Final training accuracy | Accuracy | AUC |
|---|---|---|---|
| Model 1, no augmentation | 98.9% | 68.3% | 0.75 |
| Model 1, augmentation | 80.8% | 75.0% | 0.89 |
| Model 2, no augmentation | 90.6% | 83.5% | 0.90 |
| Model 2, augmentation | 82.6% | 84.8% | 0.94 |

Augmentation closes most of the gap between training and validation accuracy. It helps the small
model most: its AUC rises from 0.75 to 0.89. The CNNs trained from scratch still stay well below
VGG16 (95.8%), which had seen 1.3 million images before it saw any food.

## How to run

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

I used Python 3.14.2, PyTorch 2.15.0 and torchvision 0.29.2 on a MacBook with an Apple M4 chip and 16 GB of memory,
training on the GPU through PyTorch's `mps` backend. The binary experiment takes about 5 minutes
and the multiclass experiment about 10 minutes there. The first VGG16 run downloads the ImageNet
weights (528 MB) to the PyTorch cache. `--device` picks `cpu`, `mps` or `cuda` (default: the
fastest available). On a CPU only, start with a subset and fewer epochs:

```bash
python -m food_cnn.experiment --task binary --max-per-class 200 --epochs 3
```

Other options: `--models simple deeper` (a subset of the models), `--train-seed 1` (another seed
for the initial weights and batch order, same split), `--augment` (random flips, rotations,
shifts and shear on the training images), `--raw-pixels` (pixel values 0-255 instead of 0-1, as
in most thesis experiments; not for VGG16), `--save-weights models/` (keep the trained weights;
they are not committed).

## Layout

```
data/README.md                  where the images come from and how they are prepared
src/food_cnn/
    config.py                   the two tasks: classes, image size, epochs, seed
    download.py                 download and extract the dataset
    data.py                     find, resize and split the images; augmentation
    models.py                   the six models
    train.py                    training loop (Adam, cross-entropy), prediction
    evaluate.py                 accuracy, precision, recall, F1, confusion matrix, ROC AUC
    experiment.py               command line: train and evaluate the models of one task
    report.py                   collect the runs into reports/results.md and figures
    thesis.py                   results reported in the thesis, for comparison
    ops.py                      convolution, pooling, activations and losses in NumPy
    transforms.py               image transformations in NumPy
    plots.py                    figures
tests/                          pytest suite
notebooks/walkthrough.ipynb     step by step run, with outputs
reports/results.md              results table
reports/runs/<task>/<model>/    history, metrics, validation predictions and figures of every run
reports/figures/                comparison figures
```

## Background reading

- Jason Brownlee, *Deep Learning for Computer Vision: Image Classification, Object Detection
  and Face Recognition in Python*, Machine Learning Mastery, 2019.
- Hung Dao, *Image Classification Using Convolutional Neural Networks*, bachelor's thesis,
  Oulu University of Applied Sciences, 2020.
- Karen Simonyan and Andrew Zisserman, *Very Deep Convolutional Networks for Large-Scale Image
  Recognition*, ICLR 2015 (the VGG16 architecture).
