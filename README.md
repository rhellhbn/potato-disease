# 🥔 Potato Disease Classification

A deep learning application to detect and classify potato leaf diseases using a CNN model, served via a REST API and a frontend interface.

---

## 📋 Overview

This project uses a Convolutional Neural Network (CNN) trained on the PlantVillage dataset to classify potato leaf images into 3 classes. The model is deployed as an API and consumed by a frontend application.

---

## 🗂️ Project Structure

```
potato-disease/
├── api/                  # Backend REST API
├── frontend/             # Frontend application
├── saved_models/         # Trained model files
├── training/
│   ├── PlantVillage/     # Dataset (organized by class)
│   └── training.ipynb    # Model training notebook
└── models.config         # Model serving configuration
```

---

## ⚙️ Model Configuration

| Parameter   | Value |
|-------------|-------|
| IMAGE_SIZE  | 256   |
| BATCH_SIZE  | 32    |
| CHANNELS    | 3     |
| EPOCHS      | 50    |
| n_classes   | 3     |

---

## 🧠 Model Architecture

A Sequential CNN with the following layers:

1. **Resize & Rescale** — resizes images to 256×256 and normalizes pixel values to [0, 1]
2. **Data Augmentation** — RandomFlip (horizontal & vertical) + RandomRotation (0.2)
3. **6× Conv2D + MaxPooling2D** — hierarchical feature extraction with 32 and 64 filters
4. **Flatten**
5. **Dense(64, relu)**
6. **Dense(3, softmax)** — outputs probabilities for 3 classes

**Optimizer:** Adam  
**Loss:** SparseCategoricalCrossentropy  
**Metric:** Accuracy

---

## 📦 Requirements

```
tensorflow
matplotlib
numpy
```

Install dependencies:

```bash
pip install tensorflow matplotlib numpy
```

---

## 🚀 Getting Started

### 1. Clone the Repository

```bash
git clone https://github.com/rhellhbn/potato-disease.git
cd potato-disease
```

### 2. Train the Model

Place the PlantVillage dataset inside `training/PlantVillage/`, then open and run `training/training.ipynb`. The trained model will be saved to `saved_models/`.

```
training/PlantVillage/
├── Potato___Early_blight/
├── Potato___Late_blight/
└── Potato___healthy/
```

### 3. Run the API

```bash
cd api
# follow setup instructions in the api folder
```

### 4. Run the Frontend

```bash
cd frontend
# follow setup instructions in the frontend folder
```

---

## 📊 Dataset Split

| Split      | Ratio |
|------------|-------|
| Training   | 80%   |
| Validation | 10%   |
| Testing    | 10%   |

The dataset pipeline uses `.cache().shuffle().prefetch()` for optimal performance.

---

## 📈 Results Visualization

The training notebook generates:
- **Training vs Validation Accuracy** and **Training vs Validation Loss** plots over 50 epochs
- A 3×3 grid of test set predictions showing actual label, predicted label, and confidence score

---
