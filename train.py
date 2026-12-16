import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split

BEST_PARAMS = {"n_estimators": 50, "max_depth": 10, "random_state": 42}
COLUMNS = {
    "Air temperature [K]": "air_temp_k",
    "Process temperature [K]": "process_temp_k",
    "Rotational speed [rpm]": "rotational_speed_rpm",
    "Torque [Nm]": "torque_nm",
    "Tool wear [min]": "tool_wear_min",
}

def load_data(path="data/ai4i2020.csv"):
    df = pd.read_csv(path).rename(columns=COLUMNS)
    return df[list(COLUMNS.values())], df["Machine failure"]

def split_data(X, y):
    return train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

def train_model(X_train, y_train):
    return RandomForestClassifier(**BEST_PARAMS).fit(X_train, y_train)

if __name__ == "__main__":
    X_train, X_test, y_train, y_test = split_data(*load_data())
    model = train_model(X_train, y_train)
    pred = model.predict(X_test)
    metrics = {"accuracy": accuracy_score(y_test, pred), "f1_score": f1_score(y_test, pred)}
    joblib.dump(model, "model.joblib")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f)
    print(metrics)
