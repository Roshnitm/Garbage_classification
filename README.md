# ♻️ Real-Time Garbage Classification using MobileNet

A Deep Learning-based Real-Time Garbage Classification system built using **MobileNet (Transfer Learning)** and OpenCV.  
This application detects and classifies garbage types using a webcam in real time.

The system uses a pre-trained **MobileNet** model fine-tuned for garbage classification to provide fast and efficient predictions.

![Garbage Classification](images/image.png)

Dataset link: [dataset](https://www.kaggle.com/datasets/sumn2u/garbage-classification-v2)
---

## 📌 Garbage Categories

The model classifies waste into the following categories:

- 🥤 Plastic
- 📄 Paper
- 🥫 Metal
- 👟 Shoe
- 🍌 Organic
- 🍾 Glass
- 🗑️ trash
- 👕 Clothes
- 🪫 Battery
- 📦 Cardboard
- 🧬 Biological


---

## 🚀 Project Overview

This project uses **Transfer Learning with MobileNet** to classify garbage types in real time.

### Workflow:

1. Capture frame from webcam
2. Detect object region
3. Resize & preprocess image for MobileNet
4. Predict garbage category
5. Display predicted label on screen

The system is optimized for:
- ⚡ Fast inference
- 💻 Lightweight performance
- 🎥 Real-time webcam detection

---

## 🛠️ Tech Stack

- TensorFlow == 2.20.0  
- OpenCV  
- NumPy  
- Pandas  
- Matplotlib  
- SciPy  

---

## ⚙️ Installation

### 1️⃣ Clone the Repository

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

### 2️⃣ Create Virtual Environment (Recommended)
```bash 
python -m venv venv
venv\Scripts\activate   # Windows
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### ▶️ Running the Application
### Run Real-Time Webcam Detection
```bash 
python waste_webcam.py 
```

