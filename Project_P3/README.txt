# README.txt - MobileNetV2 Cows vs Horses Project

This project demonstrates MobileNetV2 for binary image classification (cows vs horses) using transfer learning and fine-tuning.
It includes baseline evaluations and full training pipeline.
All scripts expect a `dataset/` folder with `train/` and `test/` subfolders, each containing `cows/` and `horses/` with images.[file:1][file:2][file:3][file:4][file:5]

## Prerequisites
- Python 3.8+ with PyTorch, torchvision, scikit-learn, matplotlib, seaborn, pandas.
- GPU recommended for training (CUDA support auto-detected).
- Dataset structure: `dataset/train/{cows,horses}/` and `dataset/test/{cows,horses}/`.[file:1][file:3]

## Script Descriptions

### plot.py [file:5]
Counts and visualizes image distribution across train/test sets for cows and horses using bar plots with seaborn. Run first to verify dataset balance.

### evaluate_MobileNetv2_sigmoid_initial.py [file:1]
Evaluates untrained MobileNetV2 (random sigmoid head, 1 output) on test set as baseline. Prints classification report and confusion matrix heatmap.

### test_MObileNetV2_initial_softmax.py [file:4]
Tests unmodified pretrained MobileNetV2 (1000 ImageNet classes) on test set by mapping horse/cow ImageNet indices.

### train_model_transfer_learning_fine_tunning.py [file:3]
Trains MobileNetV2 in two stages: transfer learning (5 epochs, classifier only) then fine-tuning (10 epochs, last 4 layers). Saves `model_vaci_cai.pth`, plots loss/accuracy curves.

### test_model_transfer_learning_fine_tunning.py [file:2]
Loads trained `model_vaci_cai.pth` and evaluates on test set. Prints final classification report; requires training first.

