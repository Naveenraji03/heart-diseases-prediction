import tkinter as tk
from tkinter import messagebox
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
import os
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
import traceback

import warnings
warnings.filterwarnings("ignore", category=UserWarning)




path = r"D:\users\naveen\downloads\heart.csv"
if not os.path.exists(path):
    raise FileNotFoundError(f"Dataset not found at {path}. Update the 'path' variable in project.py to the correct location.")

data = pd.read_csv(path)


X = data.drop('target', axis=1)
y = data['target']
labels = X.columns.tolist()

try:
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    log_model = LogisticRegression(max_iter=1000, solver='lbfgs')
    log_model.fit(X_train, y_train)
    log_acc = log_model.score(X_test, y_test)


    nb_model = GaussianNB()
    nb_model.fit(X_train, y_train)
    nb_acc = nb_model.score(X_test, y_test)


    svm_model = SVC(probability=True)
    svm_model.fit(X_train, y_train)
    svm_acc = svm_model.score(X_test, y_test)


    print(f"Logistic Regression Accuracy: {log_acc:.2%}")
    print(f"Naïve Bayes Accuracy: {nb_acc:.2%}")
    print(f"SVM Accuracy: {svm_acc:.2%}")

    print(' age: Age of the patient')
    print(' sex: 1 = male, 0 = female')
    print("Chest Pain Type (cp):,0 = typical angina,1 = atypical angina,2 = non-anginal pain,3 = asymptomatic")
    print('trestbps: Resting blood pressure (mm Hg)')
    print('chol: Serum cholesterol (mg/dl)')
    print('fbs: Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)')
    print('restecg: Resting ECG results (0 = normal, 1 = ST-T abnormality, 2 = left ventricular hypertrophy)')
    print('thalach: Maximum heart rate achieved')
    print('exang: Exercise-induced angina (1 = yes, 0 = no)')
    print('oldpeak: ST depression induced by exercise')
    print('slope: Slope of peak exercise ST segment (0 = upsloping, 1 = flat, 2 = downsloping')
    print('ca: Number of major vessels (0–3) colored by fluoroscop')
    print('thal: 1 = normal, 2 = fixed defect, 3 = reversible defect')


    
except Exception as e:
    print("Error during model training:", e)
    traceback.print_exc()
    raise

root = tk.Tk()
root.title("Heart Disease Prediction System")
root.geometry("500x700")
root.config(bg="#f0f0f0")
tk.Label(root, text="Heart Disease Prediction", font=("Helvetica", 18, "bold"), bg="#f0f0f0", fg="#d62828").pack(pady=15)
tk.Label(root, text=f"LogReg: {log_acc:.2%} | NB: {nb_acc:.2%} | SVM: {svm_acc:.2%}", font=("Arial", 11), bg="#f0f0f0", fg="#2a9d8f").pack(pady=5)


entries = []

for label_text in labels:
    frame = tk.Frame(root, bg="#f0f0f0")
    frame.pack(pady=3)
    tk.Label(frame, text=label_text, bg="#f0f0f0", font=("Arial", 11)).pack(side=tk.LEFT, padx=5)
    entry = tk.Entry(frame, width=10, font=("Arial", 11))
    entry.pack(side=tk.RIGHT, padx=5)
    entries.append(entry)

model_choice = tk.StringVar(value="Logistic Regression")
tk.Label(root, text="Select Model", font=("Arial", 11, "bold"), bg="#f0f0f0").pack(pady=5)
tk.OptionMenu(root, model_choice, "Logistic Regression", "Naïve Bayes", "SVM").pack(pady=5)



def predict_disease():
    try:
        user_input = []
        for i, e in enumerate(entries):
            val = e.get().strip()
            if not val:
                raise ValueError(f"Field '{labels[i]}' is empty.")
            try:
                user_input.append(float(val))
            except ValueError:
                raise ValueError(f"Field '{labels[i]}' must be a number.")
        input_data = np.array([user_input])
        input_scaled = scaler.transform(input_data)
        selected=model_choice.get()
        
        if selected == "Logistic Regression":
            result = log_model.predict(input_scaled)
            prob = log_model.predict_proba(input_scaled)[0][1]
        elif selected == "Naïve Bayes":
            result = nb_model.predict(input_scaled)
            prob = nb_model.predict_proba(input_scaled)[0][1]
        elif selected == "SVM":
            result = svm_model.predict(input_scaled)
            prob = svm_model.predict_proba(input_scaled)[0][1]
        else:
            raise ValueError("Unknown model selected.")

        
        if result[0] == 1:
            messagebox.showinfo("Result", f"The patient have a heart disease.\nConfidence: {prob:.2%}")
        else:
            messagebox.showinfo("Result", f"The patient is healthy.\nConfidence: {prob:.2%}")  
        try:
            log_prediction(user_input, int(result[0]), selected)
        except Exception:
            traceback.print_exc()
    except ValueError as ve:
        messagebox.showerror("Input Error", str(ve))
    except Exception as ex:
        traceback.print_exc()
        messagebox.showerror("Prediction Error", f"An unexpected error occurred: {ex}")
def show_comparison_graph():
    try:
        models = ['Logistic Regression', 'Naïve Bayes', 'SVM']
        accuracies = [log_acc, nb_acc, svm_acc]

        plt.figure(figsize=(6, 4))
        bars = plt.bar(models, accuracies, color=['#0077b6', '#f77f00', '#2a9d8f'])
        plt.ylim(0, 1)
        plt.ylabel('Accuracy')
        plt.title('Model Accuracy Comparison')

        for bar, acc in zip(bars, accuracies):
            plt.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,f'{acc:.2%}', ha='center', va='bottom', fontsize=10)

        plt.tight_layout()
        plt.show()
    except Exception as e:
        messagebox.showerror("Graph Error", f"Could not display graph: {e}")


def log_prediction(input, prediction, model_name):
    try:
        df = pd.DataFrame([input + [prediction, model_name]], columns=labels + ['prediction', 'model'])
        path1 = "prediction_log.csv"
        if os.path.exists(path1):
            df.to_csv(path1, mode='a', header=False, index=False)
        else:
            df.to_csv(path1, index=False)
    except Exception as e:
        print("Logging failed:", e)



def clear_fields():
    for e in entries:
        e.delete(0, tk.END)


tk.Button(root, text="Predict", command=predict_disease, bg="#0077b6", fg="white",font=("Arial", 12, "bold"), width=15, height=1).pack(pady=20)

tk.Button(root, text="Clear", command=clear_fields, bg="#18f92b", fg="white",font=("Arial", 12, "bold"), width=15, height=1).pack(pady=10)

tk.Button(root, text="Exit", command=root.destroy, bg="#d62828", fg="white",font=("Arial", 12, "bold"), width=15, height=1).pack(pady=10)

tk.Button(root, text="Show Accuracy Graph", command=show_comparison_graph,bg="#264653", fg="white", font=("Arial", 12, "bold"), width=20, height=1).pack(pady=10)
root.mainloop()
