# Skin Lesion Classification with HAM10000

Classifies seven types of skin lesions from dermatoscopic images, with a focus on catching melanoma.

**Live demo:** https://skin-lesion-ml.streamlit.app/

> **Disclaimer:** A learning project. It is not a medical device and must not be used for diagnosis.

## Dataset

[HAM10000](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000): 10,015 images, 7 classes, about 67% of them melanocytic nevi. Tschandl, Rosendahl & Kittler (2018), *Scientific Data* 5, 180161. Check its licence terms before reuse.

## Method

- **Split:** about 70/15/15 by `lesion_id`, stratified by diagnosis, so no lesion appears in two sets (7,002 / 1,532 / 1,481 images).
- **Model:** EfficientNet-B0 pretrained on ImageNet, then fine-tuned.
- **Imbalance:** class-weighted loss.
- **Selection:** best epoch by validation macro F1, with early stopping.

## Experiments (validation, default decision rule)

| Model | Macro F1 | Balanced accuracy | Melanoma recall |
|---|---|---|---|
| Frozen baseline (5 epochs, unweighted) | 0.31 | 0.30 | 0.38 |
| Fine-tuned, weighted loss, 224 px | 0.65 | 0.68 | 0.54 |
| + stronger augmentation | 0.68 | 0.72 | 0.61 |
| Focal loss | 0.68 | 0.72 | 0.57 |
| **300 px (selected)** | **0.71** | **0.73** | **0.59** |

The last three rows each change one thing from the 224 px model. They are single runs.

## Final test results

Melanoma threshold of 0.1, chosen on validation data.

| Metric | Score |
|---|---|
| Melanoma recall | 0.85 |
| Melanoma precision | 0.41 |
| Balanced accuracy | 0.78 |
| Macro F1 | 0.72 |
| Accuracy | 0.78 |

The trade-off: more melanomas are caught, but most melanoma alerts are false alarms.

## Explainability

Grad-CAM on a few melanoma examples showed heat mostly on the lesion, sometimes covering only part of it.

## Limitations

- `df` and `vasc` have only about 20 test images each.
- Darker skin tones are under-represented.
- Not tested on phone photos or data from other hospitals.
- Model scores are not calibrated probabilities.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

## Future work

Combine 300 px with stronger augmentation and focal loss, calibrate the scores and test on an external dataset.
