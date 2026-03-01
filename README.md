# Neural Networks & Computer Vision Practice

This repository contains experiments for image classification (100 classes with 20 meta-classes) using PyTorch and frozen backbones.

## Current Best Results (Frozen Backbones)
- **Triple Fusion (EffB2 + ConvNeXt + DenseNet121)**: **0.9596** Val Acc
- **EfficientNet-B2 + DenseHead (with TTA)**: **0.9157** Test Acc
- **EfficientNet-B0 + DenseHead**: **0.9160** Val Acc

## Key Experiments
- `experiment_template.py`: Reusable components (ResNet1D, DenseHead, etc.)
- `triple_fusion_final.py`: Ensemble of features from 3 different backbones.
- `pseudo_labelling_triple.py`: Pseudo-labeling technique for domain adaptation.
- `ultimate_fusion_final.py`: Quad-fusion (4 backbones) for maximum feature diversity.
- `inference_tta.py`: 5-crop Test-Time Augmentation.

## How to Run
1. Extract features: `python extract_all_features.py`
2. Run training: `python triple_fusion_final.py`
3. Generate TTA submission: `python inference_tta.py`
