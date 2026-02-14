# Food Classification with TensorFlow Transfer Learning (270 Classes)

This repository demonstrates how to build a high-performing food image classifier with **TensorFlow transfer learning** and **fine-tuning**.

The main educational goal is to show:
- how transfer learning works in practice,
- what optimization choices matter most,
- and which fine-tuning tips improve stability and speed.

## Live Demo

If you want to test the model directly, use the Hugging Face Space:

[Hugging Face Space - food_classification](https://huggingface.co/spaces/berkeruveyik/food_classification)

## Project Files

- `finetuned_food_270.keras`: trained Keras model
- `labels.txt`: class labels (270 lines)
- `🍔👁_Food_Vision_food_270_dataset.ipynb`: original notebook
- `🍔👁_Food_Vision_food_270_dataset-en.ipynb`: English notebook (markdown translated)
- `sample_images/`: sample images for quick inference checks

## What This Project Teaches

### 1) Transfer learning workflow
- Start from a pretrained backbone (`EfficientNetB2`)
- Freeze base layers and train a custom classification head
- Unfreeze selected layers and fine-tune with a lower learning rate

### 2) Training optimizations
- Mixed precision (`mixed_float16`) for faster training on compatible GPUs
- Efficient `tf.data` pipeline (`shuffle`, `batch`, `prefetch`)
- Callback strategy for safer long runs:
  - `ModelCheckpoint`
  - `EarlyStopping`
  - `ReduceLROnPlateau`

### 3) Evaluation and error analysis
- Accuracy and learning curves
- Confusion matrix
- Per-class precision/recall/F1
- Analysis of high-confidence wrong predictions

## Model Snapshot

- Dataset: `berkeruveyik/food_270` (Hugging Face Datasets)
- Number of classes: **270**
- Input size: **224 x 224**
- Backbone: `tf.keras.applications.EfficientNetB2(include_top=False)`
- Reported notebook accuracy: approximately **81.5%** on the test set

## Quick Local Inference

### 1) Install dependencies

```bash
pip install tensorflow pillow numpy
```

### 2) Run prediction

```python
import numpy as np
from PIL import Image
import tensorflow as tf

model = tf.keras.models.load_model("finetuned_food_270.keras")
with open("labels.txt", "r", encoding="utf-8") as f:
    class_names = [line.strip() for line in f if line.strip()]

def predict_image(path):
    img = Image.open(path).convert("RGB").resize((224, 224))
    x = np.array(img, dtype=np.float32)
    x = np.expand_dims(x, axis=0)

    probs = model.predict(x, verbose=0)[0]
    idx = int(np.argmax(probs))
    return class_names[idx], float(probs[idx])

pred_class, confidence = predict_image("sample_images/iskender.jpg")
print(f"Prediction: {pred_class} | Confidence: {confidence:.4f}")
```

## Reproduce Training in Notebook

Open `/Users/berkeruveyik/pythonDersleri/food_270/🍔👁_Food_Vision_food_270_dataset-en.ipynb` and run cells top-to-bottom to follow the full pipeline:
1. dataset preparation,
2. feature extraction,
3. fine-tuning,
4. evaluation and error analysis,
5. model export/publish steps.

## Practical Fine-Tuning Tips

- Always recompile after changing layer `trainable` settings.
- Reduce learning rate for fine-tuning (commonly 10x lower).
- Keep final softmax output in `float32` when using mixed precision.
- Prefer validation-driven checkpoints over last-epoch weights.
- Inspect confident mistakes to prioritize data improvements.
