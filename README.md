# Potato and Tomato Leaf Disease Classification

CNN classifiers for potato (3 classes) and tomato (10 classes) leaf diseases on PlantVillage. Version 2 adds **transfer learning** (MobileNetV2, EfficientNetB0) with a fair, fixed train/val/test split, and **Grad-CAM** heatmaps that show which part of the leaf each model looks at.

## Results (held-out test split)

All models are tested on the same fixed stratified split (80/10/10, seed 42; see `splits/`).

### Tomato: 10 classes, 1821 test images

| Model | Input | Test accuracy | Macro F1 | Params |
|---|---|---|---|---|
| Original CNN (original weights)* | 128px | 86.71% | 0.870 | 1.18M |
| Original CNN (retrained on fixed split) | 128px | 94.95% | 0.941 | 1.18M |
| MobileNetV2 (ImageNet, fine-tuned) | 224px | 94.18% | 0.929 | 2.27M |
| **EfficientNetB0 (ImageNet, fine-tuned)** | 224px | **95.94%** | **0.949** | 4.06M |

### Potato: 3 classes, 216 test images

| Model | Input | Test accuracy | Macro F1 | Params |
|---|---|---|---|---|
| Original CNN (original weights)* | 256px | 94.44% | 0.901 | 0.18M |
| Original CNN (retrained on fixed split) | 256px | 98.61% | 0.973 | 0.18M |
| MobileNetV2 (ImageNet, fine-tuned) | 224px | 98.61% | 0.966 | 2.26M |
| **EfficientNetB0 (ImageNet, fine-tuned)** | 224px | **99.07%** | **0.977** | 4.05M |

\* These weights came from the first version of the notebook, trained on a different batch-level split, so their training images probably overlap this test set. Treat that row as an upper bound. The retrained row is the fair baseline.

Full per-class tables, confusion matrices and training curves are in [`results/tomato_results.md`](results/tomato_results.md) and [`results/potato_results.md`](results/potato_results.md).

**Takeaways**
- On the harder 10-class tomato task, EfficientNetB0 is the best model: macro F1 0.949, against 0.941 for the retrained CNN and 0.870 for the original weights.
- Using a proper fixed split and early stopping alone brought the original CNN from 86.7% to 95.0%.
- On potato, every model is at 98–99%. The test set has only 16 "healthy" images, so the differences between the top three are 1–3 images and within noise.
- The hardest tomato classes for every model are Early blight and Target Spot.

## Grad-CAM: where does the model look?

Grad-CAM weights the last convolutional layer's feature maps by the gradient of the predicted class. The result is a heatmap: red means the region pushed the model toward its answer. Details are in [`results/GRADCAM_NOTES.md`](results/GRADCAM_NOTES.md).

![Potato Grad-CAM comparison](results/gradcam_potato_compare.png)

- In row 3, the original CNN calls a late-blight leaf *healthy* with 100% confidence and looks at the healthy centre. Both transfer models predict correctly and focus on the actual lesion at the leaf tip.
- On diseased leaves, the transfer models' attention mostly lands on the spots and lesions, while the original CNN often spreads onto the background.
- **Limitation:** for *healthy* leaves, all models put a lot of weight on the leaf edges and the background. They may be detecting "no lesions", or relying on PlantVillage's uniform lab backgrounds. Testing on field photos is a natural next step.

Tomato comparison (one test image per class): [`results/gradcam_tomato_compare_1perclass.png`](results/gradcam_tomato_compare_1perclass.png)

## Reproduce

```bash
pip install "tensorflow>=2.16,<2.21" scikit-learn matplotlib seaborn pillow opencv-python-headless
# PlantVillage colour images (potato + tomato folders), e.g. from github.com/spMohanty/PlantVillage-Dataset (raw/color)
export PLANTVILLAGE_DIR=/path/to/PlantVillage-Dataset/raw/color

python src/train_potato.py       # baseline + transfer models -> results/, models/potato/
python src/train_tomato.py
python src/gradcam.py --crop tomato --model original models/tomato/mobilenetv2.keras models/tomato/efficientnetb0.keras
```

| Path | What it is |
|---|---|
| `src/common.py` | data loading from the fixed splits, original CNN architectures |
| `src/train_potato.py`, `src/train_tomato.py` | training and evaluation of all four models |
| `src/gradcam.py` | Grad-CAM for any of the models; single image, grid and comparison figures |
| `splits/` | fixed train/val/test file lists |
| `models/` | trained `.keras` models (original `po.*`/`to.*` weights kept) |
| `results/` | tables, confusion matrices, curves, Grad-CAM figures |

**Note on class order:** the original tomato weights use the notebook's own (non-alphabetical) class order. `src/train_tomato.py` and `src/gradcam.py` remap it automatically.

---

## Version 1 (original notebook)


A deep learning project to classify diseases in potato and tomato plants using CNN models built with TensorFlow.

## Dataset

Dataset used: [Plant Village Dataset](https://www.kaggle.com/datasets/arjuntejaswi/plant-village)

Credit: @arjuntejaswi on Kaggle

### Classes

#### Potato Diseases:
- Early Blight
- Late Blight
- Healthy

#### Tomato Diseases:
- Target Spot
- Tomato Mosaic Virus
- Yellow Leaf Curl Virus
- Bacterial Spot
- Early Blight
- Healthy
- Late Blight
- Leaf Mold
- Septoria Leaf Spot
- Spider Mites

## Project Structure

- Data preprocessing and augmentation
- Model architecture with CNN layers
- Training with validation
- Performance evaluation
- Visualization of results

## Requirements

```python
tensorflow
matplotlib
gdown
numpy
scikit-learn
seaborn
```

## Model Architecture

### Potato Model
- Input Image Size: 256x256
- 6 Convolutional layers
- MaxPooling layers
- Dense layers for classification
- Data augmentation including random flips and rotations

### Tomato Model
- Input Image Size: 128x128
- 4 Convolutional layers with dropout
- MaxPooling layers
- Dense layers with dropout for classification
- Enhanced data augmentation

## Performance

Both models include:
- Training/validation accuracy plots
- Confusion matrix visualization
- Example predictions with confidence scores


![Screenshot 2024-11-07 141302](https://github.com/user-attachments/assets/6b62fc01-7bfd-47b5-93bd-950472959f04)

## Usage

1. Install dependencies:
```bash
pip install tensorflow matplotlib gdown numpy scikit-learn seaborn
```

2. Download the dataset (automatically handled in the notebook)

3. Run the training:
- For potato disease classification
- For tomato disease classification

## Model Outputs

The models save:
- Model architecture (.keras format)
- Model weights (.h5 format)

## Results Visualization

The notebook includes:
- Training/validation accuracy curves
- Loss curves
- Confusion matrices
- Sample predictions with actual vs predicted labels

## License

This project is licensed under the MIT License.

## Acknowledgments

- Dataset: Plant Village Dataset from Kaggle
- TensorFlow and Keras documentation
- Scientific Python community
