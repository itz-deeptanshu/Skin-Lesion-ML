# Skin Lesion Classification with HAM10000

Classifying seven types of skin lesions from dermatoscopic images, with a focus on melanoma detection, leakage-free evaluation and visual explanations.

> **Disclaimer:** This is a learning and research project. It is not a medical device and must not be used for diagnosis.

**Status:** Day 1 (data exploration) complete. No model has been trained yet.

## Problem

Skin lesions can look alike even when their risk differs greatly. The goal is to predict one of seven diagnoses from a single image (supervised, multi-class classification).

## Dataset

[HAM10000 on Kaggle](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000): 10,015 dermatoscopic images with diagnosis, age, sex and body site. Check the dataset's licence and citation terms before reuse. Images are not stored in this repository.

Source paper: Tschandl, P., Rosendahl, C. & Kittler, H. (2018). *The HAM10000 dataset.* Scientific Data, 5, 180161.

| Code | Diagnosis | Images |
|---|---|---|
| nv | Melanocytic nevus | 6,705 |
| mel | Melanoma | 1,113 |
| bkl | Benign keratosis | 1,099 |
| bcc | Basal cell carcinoma | 514 |
| akiec | Actinic keratosis / intraepithelial carcinoma | 327 |
| vasc | Vascular lesion | 142 |
| df | Dermatofibroma | 115 |

## Key findings so far

- **Class imbalance:** `nv` is about 67% of images. Always predicting it gives about 67% accuracy but detects no melanomas.
- **Repeated lesions:** some lesions have several photos, so data must be split by `lesion_id` to avoid leakage.
- **Unique lesions:** _add your number_
- **Missing values:** _add your result_
- **Visual artefacts seen:** _add your observations (e.g. hairs, dark corners)_
- **Under-represented groups:** _add your observations_

## Planned approach

1. Train, validation and test split (about 70/15/15), grouped by `lesion_id`
2. Image preprocessing and augmentation (training set only)
3. EfficientNet-B0 transfer learning baseline
4. Fine-tuning with class-weighted loss
5. Grad-CAM explanations and error analysis
6. Gradio demo on Hugging Face Spaces

## Evaluation

Balanced accuracy, macro F1, per-class recall (especially melanoma) and a confusion matrix. The test set is used only for the final evaluation.

## How to run

1. Create a Kaggle notebook and add the dataset above as an input.
2. Upload this repository's Day 1 notebook and run the cells in order.

Libraries: Python, pandas, Matplotlib, Pillow.

## Limitations

- Darker skin tones are under-represented.
- Images are dermatoscopic, so results may not apply to phone photos.
- Performance on data from other hospitals is untested.

## Roadmap

- [x] Data exploration
- [ ] Data split and augmentation
- [ ] Baseline model
- [ ] Fine-tuning and experiments
- [ ] Test evaluation and Grad-CAM
- [ ] Demo deployment
