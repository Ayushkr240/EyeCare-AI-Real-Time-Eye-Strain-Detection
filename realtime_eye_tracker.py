import cv2
import mediapipe as mp
import time
import joblib
import os
import numpy as np

# Load ML Model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model = joblib.load(os.path.join(BASE_DIR, "model", "eye_strain_model.pkl"))
le = joblib.load(os.path.join(BASE_DIR, "model", "label_encoder.pkl"))

mp_face = mp.solutions.face_mesh
face_mesh = mp_face.FaceMesh(refine_landmarks=True)

cap = cv2.VideoCapture(0)

blink_count = 0
blink_start = time.time()
start_time = time.time()
eye_vals = []

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = face_mesh.process(rgb)

    if result.multi_face_landmarks:
        for face in result.multi_face_landmarks:
            left = face.landmark[145]
            right = face.landmark[374]

            dist = abs(left.y - right.y)
            eye_vals.append(dist)

            if dist < 0.005:
                blink_count += 1

    elapsed = time.time() - blink_start
    if elapsed >= 60:
        blink_rate = blink_count
        blink_count = 0
        blink_start = time.time()
    else:
        blink_rate = blink_count

    session = int((time.time() - start_time) / 60)
    avg_open = round(sum(eye_vals) / len(eye_vals), 4) if eye_vals else 0

    # ---- Feature Normalization (Data Drift Fix) ----
    blink_rate = min(max(blink_rate, 3), 22)
    avg_open = min(max(avg_open, 0.006), 0.018)
    session = min(max(session, 1), 120)

    X = np.array([[blink_rate, session, avg_open]])
    pred = model.predict(X)[0]
    level = le.inverse_transform([pred])[0]

    if level == "High":
        alert = "TAKE A BREAK – EYE STRAIN HIGH!"
        color = (0, 0, 255)
    elif level == "Medium":
        alert = "Blink more & reduce brightness"
        color = (0, 255, 255)
    else:
        alert = "Eyes Healthy"
        color = (0, 255, 0)

    cv2.putText(frame, f"Strain Level: {level}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, color, 3)
    cv2.putText(frame, f"Blinks/min: {blink_rate}", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, f"Session: {session} min", (20, 110),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(frame, alert, (20, 150),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)

    cv2.imshow("EyeCare-AI Live Risk Detection", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
