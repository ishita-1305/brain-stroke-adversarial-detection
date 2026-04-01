#  Deep Learning for Brain Stroke Detection Under Adversarial Threats

##  Overview

This project presents a deep learning-based system for detecting brain stroke from medical images and evaluating model robustness under adversarial attacks. The system integrates a trained convolutional neural network with adversarial attack techniques and a detection mechanism.

---

##  Features

* Brain Stroke Detection using Deep Learning (ResNet50, DenseNet121)
* Adversarial Attack Generation (FGSM)
* Adversarial Detection
* REST API using Flask
* Interactive Frontend using React
* Real-time Prediction and Analysis

---

##  Project Structure

```
project/
├── backend/
│   ├── app.py
│   ├── config/
│   ├── models/
│   ├── utils/
│   ├── adversarial/
│   ├── training/
│   ├── tests/
│   ├── artifacts/
│   ├── logs/
│   └── data/
│
├── frontend/
│   ├── src/
│   │   ├── App.js
│   │   └── App.css
│
├── .gitignore
└── README.md
```

---

##  Model Details

* Model: ResNet50 (Transfer Learning), DenseNet121
* Framework: PyTorch
* Input Size: 224x224
* Classes: Stroke / Normal
* Loss Function: CrossEntropyLoss
* Optimizer: Adam
