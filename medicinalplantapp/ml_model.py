import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler
import pickle
import os


def train_medicinal_plant_ml_models():

    # 📂 Dataset (features extracted from plant images)
    data = pd.read_csv("dataset/medicinal_plant_features.csv")   # 🔥 update file

    # 🎯 Features & Labels
    X = data.drop("plant_name", axis=1)   # ✅ label column changed
    y = data["plant_name"]

    # 🔀 Train-Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ⚡ Feature Scaling (IMPORTANT)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    models = {}

    # 🔹 SVM
    svm = SVC(kernel='rbf')
    svm.fit(X_train, y_train)
    models["SVM"] = accuracy_score(y_test, svm.predict(X_test))

    # 🔹 Logistic Regression
    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_train, y_train)
    models["Logistic Regression"] = accuracy_score(y_test, lr.predict(X_test))

    # 🔹 Decision Tree
    dt = DecisionTreeClassifier()
    dt.fit(X_train, y_train)
    models["Decision Tree"] = accuracy_score(y_test, dt.predict(X_test))

    # 🔹 Random Forest (Best)
    rf = RandomForestClassifier(n_estimators=200)
    rf.fit(X_train, y_train)
    models["Random Forest"] = accuracy_score(y_test, rf.predict(X_test))

    # 🏆 Select Best Model
    best_model_name = max(models, key=models.get)
    print("🏆 Best Model:", best_model_name)

    best_model = {
        "SVM": svm,
        "Logistic Regression": lr,
        "Decision Tree": dt,
        "Random Forest": rf
    }[best_model_name]

    # 📁 Create folder
    os.makedirs("models", exist_ok=True)

    # 💾 Save model + scaler
    pickle.dump(best_model, open("models/medicinal_plant_model.pkl", "wb"))
    pickle.dump(scaler, open("models/scaler.pkl", "wb"))

    print("✅ Model Saved")
    print("📊 Accuracy:", models)

    return models


if __name__ == "__main__":
    print("🌿 Training ML models for Medicinal Plant Identification...")
    results = train_medicinal_plant_ml_models()
    print(results)