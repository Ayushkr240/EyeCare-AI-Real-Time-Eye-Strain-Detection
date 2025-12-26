import pandas as pd
import random

data = []

for _ in range(500):
    blink_rate = random.randint(3, 22)
    session = random.randint(1, 120)
    eye_open = round(random.uniform(0.006, 0.018), 4)

    if blink_rate >= 15 and session <= 20 and eye_open >= 0.014:
        strain = "Low"
    elif blink_rate >= 10 and session <= 60:
        strain = "Medium"
    else:
        strain = "High"

    data.append([blink_rate, session, eye_open, strain])

df = pd.DataFrame(data, columns=[
    "blink_rate","session_minutes","eye_openness","strain_level"
])

df.to_csv("eye_strain_data.csv", index=False)
print("Dataset generated with", len(df), "records")
