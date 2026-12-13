# Tomato leaf disease classification - results

Fixed stratified split `splits/tomato.json`: train 14523 / val 1816 / test 1821 images, 10 classes, seed 42. All numbers are on the held-out test split. Inference timed on a shared CPU (another training job was running), so treat latency as approximate.

| Model | Input | Test accuracy | Macro F1 | Params | Inference ms/img (batch 1) | ms/img (batch 32) | Epochs | Train time |
|---|---|---|---|---|---|---|---|---|
| Original CNN (pre-trained weights) | 128px | 86.71% | 0.8704 | 1,180,170 | 2.6 | 0.61 | 75 | n/a (from notebook) |
| Original CNN (retrained, our split) | 128px | 94.95% | 0.9406 | 1,180,170 | 1.1 | 0.43 | 35 | 25.1 min |
| MobileNetV2 (ImageNet, fine-tuned) | 224px | 94.18% | 0.9294 | 2,270,794 | 7.7 | 1.90 | 8 + 5 | 8.2 min |
| EfficientNetB0 (ImageNet, fine-tuned) | 224px | 95.94% | 0.9494 | 4,062,381 | 11.8 | 3.03 | 8 + 5 | 12.9 min |

The original notebook reported 87.5% test accuracy on its own (batch-level) split after 75 epochs.

**Caveat:** the *Original CNN (pre-trained weights)* row uses the notebook's weights, whose training set was drawn from the same PlantVillage images and very likely overlaps our test split, so it may be optimistic. *Original CNN (retrained)* is the fair baseline for the same architecture.

## Per-class F1 (test)

| Class | Original CNN (pre-trained weights) | Original CNN (retrained, our split) | MobileNetV2 (ImageNet, fine-tuned) | EfficientNetB0 (ImageNet, fine-tuned) | Support |
|---|---|---|---|---|---|
| Bacterial_spot | 0.8785 | 0.9425 | 0.9577 | 0.9741 | 213 |
| Early_blight | 0.7910 | 0.8925 | 0.8409 | 0.8649 | 100 |
| Late_blight | 0.8137 | 0.9181 | 0.9282 | 0.9632 | 191 |
| Leaf_Mold | 0.8667 | 0.9405 | 0.9430 | 0.9792 | 96 |
| Septoria_leaf_spot | 0.8943 | 0.9326 | 0.9176 | 0.9690 | 178 |
| Spider_mites Two-spotted_spider_mite | 0.8168 | 0.9471 | 0.9091 | 0.9187 | 168 |
| Target_Spot | 0.8912 | 0.9130 | 0.8514 | 0.8625 | 141 |
| Tomato_Yellow_Leaf_Curl_Virus | 0.8787 | 0.9860 | 0.9870 | 0.9944 | 536 |
| Tomato_mosaic_virus | 0.9589 | 0.9730 | 0.9867 | 0.9867 | 38 |
| healthy | 0.9143 | 0.9610 | 0.9726 | 0.9812 | 160 |

## Notes

- **Original CNN (pre-trained weights)**: Weights from the original notebook (75 epochs on its own batch-level split). That training set very likely overlaps our test images, so this number may be optimistic. The notebook used its own class order, so outputs are remapped to the alphabetical order of splits/tomato.json.
- **Original CNN (retrained, our split)**: Same architecture, trained from scratch on splits/tomato.json; Adam 1e-3, batch 32, max 40 epochs, EarlyStopping(val_loss, patience 6, restore best). Reload check: `tf.keras.models.load_model` gives 94.95% (matches).
- **MobileNetV2 (ImageNet, fine-tuned)**: 224px, ImageNet weights. Stage 1: frozen backbone, Adam 1e-3, 8 epochs. Stage 2: top 30 backbone layers unfrozen (BatchNorm kept frozen), Adam 1e-5, 5 epochs. Grad-CAM layer: 'out_relu'. Reload check: `tf.keras.models.load_model` gives 94.18% (matches).
- **EfficientNetB0 (ImageNet, fine-tuned)**: 224px, ImageNet weights. Stage 1: frozen backbone, Adam 1e-3, 8 epochs. Stage 2: top 30 backbone layers unfrozen (BatchNorm kept frozen), Adam 1e-5, 5 epochs. Grad-CAM layer: 'top_activation'. Reload check: `tf.keras.models.load_model` gives 95.94% (matches).

Confusion matrices: `results/tomato_cm_<model>.png`; training curves: `results/tomato_curves_<model>.png`.
