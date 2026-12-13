# Grad-CAM notes

**What it is.** Grad-CAM (Gradient-weighted Class Activation Mapping) shows which parts of an image a CNN relied on for its prediction. It takes the feature maps of the last convolutional layer and asks how much a small change in each map would change the score of the predicted class (the gradient). It averages those gradients into one importance weight per feature map, adds the maps up using those weights, keeps only the positive part, and scales the result up to the image size. Red areas pushed the model toward its answer and blue areas mattered little. It is a rough, low-resolution guide, not a pixel-exact segmentation, because the last conv layer is small: 4x4 for the potato CNN, 8x8 for the tomato CNN and 7x7 for MobileNetV2/EfficientNetB0.

## How to run (from the repo root, using `../venv/bin/python`)

```bash
# Original CNNs (architecture from src/common.py + original weights)
python src/gradcam.py --crop potato --weights-only original   # -> results/gradcam_potato_original_cnn.png
python src/gradcam.py --crop tomato --weights-only original   # -> results/gradcam_tomato_original_cnn.png

# A trained transfer model (layer auto-detected, or name it)
python src/gradcam.py --crop tomato --model models/tomato/mobilenetv2.keras --layer out_relu
python src/gradcam.py --crop tomato --model models/tomato/efficientnetb0.keras --layer top_activation

# Side-by-side comparison on the same images -> results/gradcam_<crop>_compare.png
python src/gradcam.py --crop tomato --model original models/tomato/mobilenetv2.keras models/tomato/efficientnetb0.keras

# One arbitrary image
python src/gradcam.py --crop potato --weights-only original --image path/to/leaf.jpg
```

Options: `--per-class N` (default 2) and `--seed S` (default 42) control which test-split images are picked. `--layer` takes one value per model, and `auto` means auto-detect. `--out` overrides the output path. A red title means a wrong prediction. The original tomato weights were trained with the notebook's non-alphabetical class order, so the script remaps their outputs to the order in `splits/tomato.json`. Without that remap, almost every tomato prediction looks wrong.

## Observations (original CNNs, 2 test images per class, seed 42)

- **Tomato (128px, 8x8 map):** 17 of 20 samples are correct. The heatmaps mostly sit on the leaf, not the background. Several highlight disease symptoms: dark spots on Early blight, the brown dead tissue on one Late blight leaf, and the yellow patches on one Septoria leaf. Others focus on a single leaf edge (Spider mites, Target Spot, Yellow Leaf Curl Virus), which is hard to read as symptom-driven. On one healthy leaf the strongest area is the left image border and background. One Leaf Mold image shows a bright frame along the image border. The three errors are Leaf Mold predicted as Late blight (42%), Leaf Mold predicted as healthy (69%) and Septoria predicted as Spider mites (30%), and all three have low confidence.
- **Potato (256px, 4x4 map):** 5 of 6 samples are correct. Because the map is only 4x4, the heatmaps are broad blobs, and often a large share of the heat lands on the background or image corners. Examples are the bottom-left corner on the first Early blight image and the background top-left on the second Late blight image. The misclassified Late blight leaf (predicted healthy at 100%) has its heat on the healthy-looking centre of the leaf, while the lesion at the bottom edge gets little weight. That fits the wrong "healthy" answer. Of the two healthy leaves, one has its heat in the leaf centre and the other mostly around the leaf edges and background. On the second Early blight image the hottest spot is the leaf's shadow in the bottom-right corner. Overall the potato CNN's maps are too coarse to say confidently that it looks at lesions, even though its test accuracy is high (94.4% on this split).
