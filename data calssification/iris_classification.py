"""
Project 2: Data Classification Using AI
DecodeLabs Industrial Training Kit (Batch 2026)

This script implements an end-to-end Machine Learning pipeline using Supervised Learning
to classify Iris species based on spatial measurements.

Author: Ahmed (DecodeLabs Intern)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score, ConfusionMatrixDisplay

def main():
    print("=" * 60)
    print(" PROJECT 2: DATA CLASSIFICATION USING AI (KNN)")
    print("=" * 60 + "\n")

    # ==========================================
    # A. INPUT PHASE
    # ==========================================
    print("[INFO] A. INPUT PHASE: Loading and preparing data...")
    
    # 1. Load the Iris dataset
    iris = load_iris()
    X = pd.DataFrame(iris.data, columns=iris.feature_names)
    y = iris.target
    target_names = iris.target_names
    
    print(f"       -> Dataset loaded: {X.shape[0]} Total Samples, {X.shape[1]} Dimensions/Features.")
    print(f"       -> Classes: {', '.join(target_names)}\n")

    # 2. Train-Test Split
    # Shuffle the dataset to eliminate order bias before splitting.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, shuffle=True, stratify=y
    )
    
    print("       -> Data Split Complete (Shuffle=True applied):")
    print(f"          Training Set: {X_train.shape[0]} samples")
    print(f"          Test Set: {X_test.shape[0]} samples\n")


    # ==========================================
    # B. PROCESS PHASE
    # ==========================================
    print("[INFO] B. PROCESS PHASE: Scaling and Algorithmic Execution...")
    
    # 1. Feature Scaling
    # Standardize features by removing the mean and scaling to unit variance.
    scaler = StandardScaler()
    
    # Fit the scaler only on the training set to prevent data leakage, then transform both
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    print("       -> Feature Scaling Applied (Mean=0, Var=1).")

    # 2. Model Training: K-Nearest Neighbors (KNN)
    k_neighbors = 5
    knn_model = KNeighborsClassifier(n_neighbors=k_neighbors)
    knn_model.fit(X_train_scaled, y_train)
    
    print(f"       -> KNN Model (k={k_neighbors}) trained on scaled data.\n")


    # ==========================================
    # C. OUTPUT PHASE
    # ==========================================
    print("[INFO] C. OUTPUT PHASE: Evaluation and Metrics...\n")
    
    # 1. Model Predictions on validation test set
    y_pred = knn_model.predict(X_test_scaled)
    
    # 2. Final Classification Metrics (Emphasizing F1 Score)
    print("--- Final Classification Metrics ---")
    print(classification_report(y_test, y_pred, target_names=target_names))
    
    macro_f1 = f1_score(y_test, y_pred, average='macro')
    weighted_f1 = f1_score(y_test, y_pred, average='weighted')
    
    print(f"[METRIC] Final Macro F1-Score:    {macro_f1:.4f}")
    print(f"[METRIC] Final Weighted F1-Score: {weighted_f1:.4f}\n")
    
    # 3. Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print("--- Confusion Matrix (Raw) ---")
    cm_df = pd.DataFrame(cm, index=[f"True {name.capitalize()}" for name in target_names], 
                             columns=[f"Pred {name.capitalize()}" for name in target_names])
    print(cm_df)
    
    # Plotting and exporting the Confusion Matrix
    print("\n[INFO] Generating and saving Confusion Matrix plot...")
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[name.capitalize() for name in target_names])
    fig, ax = plt.subplots(figsize=(8, 6))
    disp.plot(cmap=plt.cm.Blues, ax=ax)
    plt.title("Confusion Matrix: Iris Classification (Supervised Learning)")
    
    # Save the plot securely to the current directory
    plot_filename = "confusion_matrix.png"
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"[INFO] Confusion Matrix visualization successfully saved as '{plot_filename}'")
    
    print("\n" + "=" * 60)
    print(" PROJECT EXECUTION COMPLETE ")
    print("=" * 60)

if __name__ == "__main__":
    main()
