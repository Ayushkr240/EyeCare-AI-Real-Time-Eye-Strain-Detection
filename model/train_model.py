import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "..", "data", "eye_strain_data.csv")

df = pd.read_csv(DATA_PATH)

X = df[["blink_rate", "session_minutes", "eye_openness"]]
y = df["strain_level"]

le = LabelEncoder()
y_enc = le.fit_transform(y)

X_train, X_test, y_train, y_test = train_test_split(X, y_enc, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=150)
model.fit(X_train, y_train)

joblib.dump(model, "eye_strain_model.pkl")
joblib.dump(le, "label_encoder.pkl")

print("Model trained and saved successfully!")
