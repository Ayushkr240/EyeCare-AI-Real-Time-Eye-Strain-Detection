# EyeCare-AI – Real-Time Eye Strain Detection System

EyeCare-AI is a real-time computer vision and machine learning system that predicts eye strain using webcam-based eye tracking.

The system extracts blink rate, eye openness and session duration, then classifies fatigue risk as Low, Medium or High.

---

FEATURES

• Real-time webcam eye tracking  
• Blink rate measurement  
• Session time monitoring  
• ML-based eye strain prediction  
• Smart fatigue alerts

---

TECH STACK

Computer Vision : OpenCV, MediaPipe  
Machine Learning : RandomForest (Scikit-learn)  
Data Processing : NumPy, Pandas  
Model Storage : Joblib  
Language : Python

---

PROJECT STRUCTURE

EyeCare-AI/
├── model/
│ ├── eye_strain_model.pkl
│ ├── label_encoder.pkl
│ └── train_model.py
│
├── data/
│ ├── eye_strain_data.csv
│ └── generate_dataset.py
│
├── realtime_eye_tracker.py
├── requirements.txt
└── README.md

---

INSTALLATION

pip install -r requirements.txt

---

RUN PROJECT

python realtime_eye_tracker.py

Press ESC to exit.

---

OUTPUT

Strain Level: High  
TAKE A BREAK – EYE STRAIN HIGH!

---

RESUME POINT

Developed a real-time Eye Strain Detection System using MediaPipe and OpenCV to extract physiological features and trained an ML classifier to predict fatigue risk with live alerts.
