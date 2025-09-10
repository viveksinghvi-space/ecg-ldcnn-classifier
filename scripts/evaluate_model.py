import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report

def evaluate_model(model, X_test, y_test):
    print("\nStep 4: Evaluating model...")

    # Predictions
    y_pred = model.predict(X_test)
    y_pred_classes = np.argmax(y_pred, axis=1)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_classes, labels=[0, 1, 2])
    labels = ['Normal (0)', 'Atrial (1)', 'Ventricular (2)']

    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=labels, yticklabels=labels)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.title("Confusion Matrix")
    plt.tight_layout()
    plt.show()

    # Classification report (handles missing classes gracefully)
    print("\nClassification Report:\n")
    print(classification_report(
        y_test, y_pred_classes,
        labels=[0, 1, 2],
        target_names=labels,
        zero_division=0
    ))
