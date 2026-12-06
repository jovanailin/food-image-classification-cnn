# Results

Written by `python -m food_cnn.report` from the runs in `reports/runs/`.
"Thesis" columns are the numbers reported in the thesis (Keras, Google Colab): accuracy is
computed from the confusion matrices printed there, AUC is read from the ROC figures (for the
multiclass task, the mean of the ten per-class AUCs). "Here" columns come from the runs in
this repository. Both are measured on a 20% validation split, but not on the same images.
Here every model gets pixel values scaled to 0-1 (VGG16: standardised with the ImageNet
mean and standard deviation). Rows marked "pixels 0-255" feed the unscaled values, as the
thesis did for most models (see `thesis.INPUT_SCALING`).

### Binary task: sushi, cheesecake

224 x 224 pixels. Validation set: 20% of the images.

| Model | Trainable parameters | Epochs | Accuracy, thesis | Accuracy, here | AUC, thesis | AUC, here | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|---|---|---|---|---|
| Model 1: simple CNN | 23,907,521 | 10 | 65.3% | 68.3% | 0.69 | 0.75 | 0.74 | 0.56 | 0.64 | 1.0 min |
| Model 1: simple CNN, pixels 0-255 | 23,907,521 | 10 |  | 56.3% |  | 0.64 | 0.56 | 0.62 | 0.59 | 1.1 min |
| Model 1: simple CNN + augmentation | 23,907,521 | 10 |  | 75.0% |  | 0.89 | 0.68 | 0.94 | 0.79 | 1.5 min |
| Model 2: deeper CNN | 25,977,633 | 10 | 74.3% | 83.5% | 0.85 | 0.90 | 0.82 | 0.86 | 0.84 | 3.1 min |
| Model 2: deeper CNN, pixels 0-255 | 25,977,633 | 10 |  | 76.8% |  | 0.87 | 0.73 | 0.85 | 0.79 | 3.0 min |
| Model 2: deeper CNN + augmentation | 25,977,633 | 10 |  | 84.8% |  | 0.94 | 0.80 | 0.93 | 0.86 | 3.4 min |
| Model 3: VGG16 transfer | 6,423,041 | 10 | 91.3% | 95.8% | 0.97 | 0.99 | 0.95 | 0.97 | 0.96 | 0.1 min (+ 23 s) |

### Multiclass task: hot dog, sandwich, donut, fries, ice cream, cheesecake, sushi, burger, pizza, samosa

128 x 128 pixels. Validation set: 20% of the images.

| Model | Trainable parameters | Epochs | Accuracy, thesis | Accuracy, here | AUC, thesis | AUC, here | Precision | Recall | F1 | Training time |
|---|---|---|---|---|---|---|---|---|---|---|
| Model 1: simple CNN | 7,393,610 | 20 | 27.1% | 43.6% | 0.61 | 0.80 | 0.42 | 0.37 | 0.38 | 3.8 min |
| Model 1: simple CNN, pixels 0-255 | 7,393,610 | 20 |  | 30.6% |  | 0.66 | 0.26 | 0.25 | 0.25 | 4.1 min |
| Model 2: deeper CNN | 8,409,866 | 20 | 53.0% | 51.5% | 0.87 | 0.86 | 0.49 | 0.44 | 0.44 | 4.8 min |
| Model 3: VGG16 transfer | 2,099,978 | 20 | 78.8% | 85.2% | 0.97 | 0.99 | 0.86 | 0.84 | 0.85 | 0.4 min (+ 49 s) |

Training time is the sum of the epochs. For VGG16 it covers the head only; the time to run
the frozen base once over all images is given in brackets.

## How much one run varies

The same model and split, trained again with different seeds for the initial weights,
the batch order and dropout. Seed 123 is the run in the tables above.

| Task | Model | Seeds | Accuracy per seed | Mean | Range | Mean AUC | Thesis accuracy |
|---|---|---|---|---|---|---|---|
| binary | Model 1: simple CNN | 1, 2, 3, 4, 123 | 72.5%, 73.8%, 70.0%, 70.3%, 68.3% | 71.0% | 68.3% to 73.8% | 0.79 | 65.3% |
| binary | Model 2: deeper CNN | 1, 2, 3, 4, 123 | 75.5%, 81.5%, 81.8%, 83.5%, 83.5% | 81.2% | 75.5% to 83.5% | 0.91 | 74.3% |
| binary | Model 3: VGG16 transfer | 1, 2, 3, 4, 123 | 95.5%, 95.5%, 95.0%, 96.3%, 95.8% | 95.6% | 95.0% to 96.3% | 0.99 | 91.3% |

Runs made with device mps, PyTorch 2.15.0, Python 3.14.2.
