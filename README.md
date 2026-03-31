# 🚧 Road Damage Detection System (RDD2022)

### AI-Powered Road Damage Detection using YOLOv8

**Note** - This is currently a work in production 
---

## 📌 Overview

This project implements an **end-to-end computer vision pipeline** for detecting road damages using the **RDD2022 dataset** and **YOLOv8**.  
It enables automated identification of road defects such as potholes, cracks, and surface wear.

The system includes:
- Model training pipeline
- Inference engine
- Evaluation dashboard
- Prediction history tracking
- Backend API for serving predictions

---

## 🎯 Objectives

- Detect road damages with high accuracy
- Provide visual and quantitative evaluation metrics
- Build a scalable backend for real-world deployment
- Maintain prediction logs and history

---

## 🧠 Model Details

- **Model:** YOLOv8 (Ultralytics)
- **Task:** Object Detection
- **Dataset:** RDD2022
- **Classes:**
  - Longitudinal cracks
  - Transverse cracks
  - Alligator cracks
  - Potholes

---

## 🏗️ Project Architecture
```

road-damage-detection/

│

├── data/

│  ├── raw/

│  ├── processed/

│

├── runs/

│  ├── detect/

│

├── src/

│  ├── training/

│  │  └── train.py

│  ├── inference/

│  │  └── infer.py

│  ├── backend/

│  │  ├── main.py

│  │  ├── routes/

│  │  ├── services/

│  │  └── templates/

│

├── configs/

│  ├── data.yaml

│  ├── train.yaml

│  ├── infer.yaml

│

├── static/

├── templates/

│  ├── index.html

│  ├── history.html

│  ├── evaluation.html

│

├── requirements.txt

├── README.md

└── LICENSE

```
---

## ⚙️ Features

### 🔹 Model Training
- Custom training on RDD2022 dataset
- Configurable hyperparameters
- Automatic logging of metrics

### 🔹 Inference Engine
- Image upload prediction
- Batch processing support
- Bounding box visualization

### 🔹 Evaluation Dashboard
- Precision, Recall, mAP
- Confusion Matrix
- PR Curve, F1 Curve

### 🔹 Backend System (FastAPI)
- REST API for predictions
- Prediction history tracking
- Image + metadata storage

### 🔹 Database Support (Planned/Optional)
- PostgreSQL integration
- Batch tracking
- Analytics storage

---

## 🚀 Installation

### 1. Clone Repository
```bash
git clone https://github.com/your-username/road-damage-detection.git
cd road-damage-detection
```

### **2. Create Virtual Environment**

```
python -m venv venv
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
```

### **3. Install Dependencies**

```
pip install -r requirements.txt
```

----------

## **🧪 Training**

```
python src/training/train.py
```

Or using YOLO CLI:

```
yolo detect train data=configs/data.yaml model=yolov8s.pt epochs=20 imgsz=640
```

----------

## **🔍 Inference**

```
python src/inference/infer.py
```

----------

## **🌐 Run Backend Server**

```
uvicorn src.backend.main:app --reload
```

Open:

```
http://127.0.0.1:8000
```

----------

## **📊 Evaluation Metrics**

  

Results stored in:

```
runs/detect/<experiment_name>/
```

Includes:

-   confusion_matrix.png
    
-   PR_curve.png
    
-   results.csv
    

----------

## **📁 Dataset**

  

RDD2022 dataset structure:

```
data/raw/
├── train/
├── val/
├── test/
```

----------

## **📈 Future Enhancements**

-   PostgreSQL integration (pgAdmin4)
    
-   Real-time video detection
    
-   Mobile deployment
    
-   Model optimization (ONNX/TensorRT)
    
-   Cloud deployment (AWS/GCP)
    

----------

## **🧑‍💻 Tech Stack**

-   Python
    
-   FastAPI
    
-   YOLOv8 (Ultralytics)
    
-   OpenCV
    
-   PostgreSQL (optional)
    
-   HTML/CSS (Frontend)
    

----------

## **📸 Sample Output**

-   Bounding box predictions on road images 
    
-   Detection confidence scores
    
-   Visual evaluation metrics
    

----------

## **🤝 Contributing**

  

Contributions are welcome!

1.  Fork the repository
    
2.  Create a feature branch
    
3.  Commit your changes
    
4.  Open a Pull Request
    

----------

## **📬 Contact**

  

For queries or collaboration:

  

**Name:**  Aditya Singh

**Email:**  aditya.si181@gmail.com

----------

## **⭐ Acknowledgements**

-   RDD2022 Dataset
    
-   Ultralytics YOLO
    
-   OpenCV community
    

----------

## **📜 License**

  

This project is licensed under the MIT License. See  LICENSE  file for details.

---

