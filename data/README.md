# Data

The images are not stored in this repository. They come from the Kaggle dataset
[Food Image Classification Dataset](https://www.kaggle.com/datasets/harishkumardatalab/food-image-classification-dataset)
(34 food categories, about 24,000 images, a 1.8 GB zip, licence CC0-1.0). Ten of the
categories are used here.

## Download

```bash
python -m food_cnn.download
```

This downloads the zip from Kaggle's public download endpoint (no account needed at the time
of writing), extracts the ten categories into `data/raw/food/<category>/` (548 MB) and deletes
the zip.

If that download is refused, use the Kaggle command line tool with your own API token. Create
the token on your Kaggle account page (*Settings, API, Create New Token*), save it as
`~/.kaggle/kaggle.json` with `chmod 600`, and run

```bash
pip install kaggle
kaggle datasets download -d harishkumardatalab/food-image-classification-dataset
python -m food_cnn.download --zip food-image-classification-dataset.zip
```

The token stays in your home folder; nothing in this repository reads it, and it must never be
committed. Downloading the zip by hand from the Kaggle page and passing it to `--zip` works too.

## What is used

| Folder | Images | Binary task | Multiclass task |
|---|---|---|---|
| Hot Dog | 1,548 | | yes |
| Sandwich | 1,500 | | yes |
| Donut | 1,500 | | yes |
| Fries | 1,500 | | yes |
| ice_cream | 1,000 | | yes |
| cheesecake | 1,000 | yes (label 1) | yes |
| sushi | 1,000 | yes (label 0) | yes |
| burger | 331 | | yes |
| pizza | 275 | | yes |
| samosa | 244 | | yes |
| **total** | **9,898** | **2,000** | **9,898** |

Every image is converted to RGB and resized to a square (224 x 224 for the binary task,
128 x 128 for the multiclass task) with bilinear interpolation, without cropping. Each class
is split 80/20 into training and validation images (seed 123).

`data/processed/` holds the resized images as `.npz` files after the first run, so later runs
skip decoding the JPEGs. Both `data/raw/` and `data/processed/` are ignored by git.
