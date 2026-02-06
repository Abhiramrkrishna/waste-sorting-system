# Smart Waste Classification System ♻️

![Python](https://img.shields.io/badge/Python-3.8%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![License](https://img.shields.io/badge/License-MIT-green)

## 📖 Overview
This project is a computer vision application designed to classify waste items into recyclable categories (Organic vs. Recyclable). It utilizes **Transfer Learning** with a VGG16 backbone to achieve high accuracy with a limited dataset.

**Note:** This project originated as a capstone for the *IBM Applied AI Coursera Course*. However, I have significantly **refactored the original monolithic Jupyter Notebook into a modular Python codebase** to demonstrate production-ready software engineering practices.

## ⚙️ Architecture & Key Features
Instead of a linear script, the project is structured to mimic a real-world ML pipeline:

* **Modular Design:** Data loading, model definition, and training loops are decoupled.
* **Transfer Learning:** Uses ImageNet weights (VGG16) for feature extraction.
* **Two-Stage Training:** Implements an automated pipeline that first trains the head (classifier) and then unfreezes the top layers for fine-tuning.
* **Data Augmentation:** Robust preprocessing to handle real-world image variances (shearing, zooming, flipping).

## 📂 Project Structure
```text
waste-sorting-system/
├── src/
│   ├── dataset.py    # Encapsulated data loading & augmentation logic
│   ├── model.py      # VGG16 architecture w/ flexible freezing
│   └── train.py      # CLI-enabled training loop
├── requirements.txt
└── README.md
```
## 🚀 How to Run

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```
### 2. Prepare Data
Ensure your dataset is structured as follows:
```text
data/
    TRAIN/
        O/  (Organic)
        R/  (Recyclable)
    TEST/
        ...
```
### 3. Run Training
Run the training script from the terminal. You can specify the dataset location and epochs.
```bash
python src/train.py --data_dir ./data/TRAIN --epochs 15
```
## 📊 Performance
* **Base Model:** VGG16 (Pre-trained on ImageNet)
* **Optimizer:** Adam (lr=0.001 for feature extraction, lr=0.0001 for fine-tuning).
* **Loss Function:** Categorical Cross-Entropy

## 📜 Credits
Original dataset and problem statement provided by the IBM Skills Network (Coursera). 
Refactoring and pipeline engineering by **Abhiram Radha Krishna**.