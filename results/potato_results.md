# Potato leaf disease - model comparison

Same fixed stratified split for all models (`splits/potato.json`: train 1721 / val 215 / test 216), seed 42. Metrics are on the test split.

| Model | Input | Test acc | Macro F1 | Params | CPU ms/img (batch 1) | Train time | Epochs |
|---|---|---|---|---|---|---|---|
| Original CNN (pre-trained weights) * | 256px | 94.44% | 0.9006 | 0.18M | 6.4 | - | - |
| Original CNN (retrained, our split) | 256px | 98.61% | 0.9725 | 0.18M | 13.7 | 13.8 min | 42 |
| MobileNetV2 (ImageNet, fine-tuned) | 224px | 98.61% | 0.9664 | 2.26M | 67.4 | 2.7 min | 10 frozen + 8 fine-tune |
| EfficientNetB0 (ImageNet, fine-tuned) | 224px | 99.07% | 0.9770 | 4.05M | 120.4 | 4.0 min | 10 frozen + 8 fine-tune |

\* Trained by the original notebook on its own batch-level split of the same PlantVillage potato images; its training data very likely overlaps our test split, so this number may be optimistic (not a clean held-out estimate).

Inference latency was measured on a shared CPU (another training job ran concurrently), so treat it as a relative comparison only. Train time is also affected.

## Per-class F1 (test)

| Model | Early_blight | Late_blight | healthy |
|---|---|---|---|
| Original CNN (pre-trained weights) | 0.9852 | 0.9362 | 0.7805 |
| Original CNN (retrained, our split) | 0.9950 | 0.9849 | 0.9375 |
| MobileNetV2 (ImageNet, fine-tuned) | 1.0000 | 0.9848 | 0.9143 |
| EfficientNetB0 (ImageNet, fine-tuned) | 1.0000 | 0.9899 | 0.9412 |

## Saved models (reload check)

- `models/potato/original_cnn_retrained.keras`: reloaded test acc 98.61% (matches)
- `models/potato/mobilenetv2.keras`: reloaded test acc 98.61% (matches)
- `models/potato/efficientnetb0.keras`: reloaded test acc 99.07% (matches)
