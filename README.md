# 🧠 Deep Learning for Brain Stroke Detection Under Adversarial Threats

## 📌 Overview

This project presents a deep learning-based system for detecting brain stroke from medical images and evaluating model robustness under adversarial attacks. The system integrates a trained convolutional neural network with adversarial attack techniques and a detection mechanism.

---

## 🚀 Features

* 🧠 Brain Stroke Detection using Deep Learning (ResNet50, DenseNet121)
* ⚠️ Adversarial Attack Generation (FGSM)
* 🔍 Adversarial Detection
* 🌐 REST API using Flask
* 🎨 Interactive Frontend using React
* 📊 Real-time Prediction and Analysis

---

## 🧩 Project Structure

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

## 🧠 Model Details

* Model: ResNet50 (Transfer Learning), DenseNet121
* Framework: PyTorch
* Input Size: 224x224
* Classes: Stroke / Normal
* Loss Function: CrossEntropyLoss
* Optimizer: Adam

---

## ⚔️ Adversarial Approach

* Method: Fast Gradient Sign Method (FGSM)
* Perturbation applied using gradient of loss

### 📉 Confidence Drop Formula:

```
|Original Confidence - Adversarial Confidence|
```

---

## ⚙️ Backend Setup (Flask)

### 1. Navigate to backend

```
cd backend
```

### 2. Install dependencies

```
pip install torch torchvision flask flask-cors pillow tqdm
```

### 3. Train Model

```
python training/train_model.py
```

### 4. Run Server

```
python app.py
```

### Server runs at:

```
http://127.0.0.1:5000/
```

---

## 🌐 API Endpoints

### Stroke Prediction

```
POST /api/predict
```

### Adversarial Analysis

```
POST /api/adversarial
```

---

## 🎨 Frontend Setup (React)

### 1. Navigate to frontend

```
cd frontend
```

### 2. Install dependencies

```
npm install
```

### 3. Run app

```
npm start
```

### Runs at:

```
http://localhost:3000
```

---

## 🧪 Example Output

### Stroke Detection

```json
{
  "class": "Stroke",
  "confidence": 0.9828
}
```

### Adversarial Analysis

```json
{
  "original": {
    "class": "Normal",
    "confidence": 0.98
  },
  "adversarial": {
    "class": "Stroke",
    "confidence": 0.65
  },
  "detection": {
    "is_adversarial": true,
    "confidence_drop": 0.33
  }
}
```

---

## 📊 Results

* Training Accuracy: ~96%
* Validation Accuracy: ~98%
* Robustness tested using adversarial perturbations

---

## 🧠 Key Concepts Used

* Transfer Learning
* Convolutional Neural Networks (CNN)
* Adversarial Machine Learning
* FGSM Attack
* REST API Development
* Frontend-Backend Integration

---

## ⚠️ Limitations

* Model trained on CPU (no GPU acceleration)

---

## 🚀 Future Improvements

* Use advanced attacks (PGD, CW)
* Train dedicated adversarial detection model
* Deploy on cloud (AWS / GCP)
* Add user authentication & history tracking

---

## 👩‍💻 Author

* Name: Ishita Srivastava
* Project Type: Final Year Project

---

## 📌 Conclusion

This project demonstrates a complete pipeline for medical image classification along with robustness evaluation, making it a reliable and practical AI system for real-world healthcare applications.

---
