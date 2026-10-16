# AI-generated
import os
import json
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report
)
from src.config import RESULTS_DIR, LABEL_MAPPING

def evaluate_and_save(true_labels: list, pred_labels: list, model_name: str):
    """
    Laskee metriikat (Accuracy, Precision, Recall, F1), 
    tulostaa raportin ja tallentaa sekaannusmatriisin kuvana.
    """
    print(f"\n--- Evaluoidaan malli: {model_name.upper()} ---")
    
    # Poistetaan mahdolliset "error"-vastaukset evaluaatiosta (API-virheet)
    valid_indices = [i for i, p in enumerate(pred_labels) if p in LABEL_MAPPING.values()]
    y_true = [true_labels[i] for i in valid_indices]
    y_pred = [pred_labels[i] for i in valid_indices]
    
    errors = len(pred_labels) - len(valid_indices)
    if errors > 0:
        print(f"Huom: Ohitettiin {errors} virheellistä/puuttuvaa API-vastausta.")

    labels_order = ["negative", "neutral", "positive"]

    # Lasketaan metriikat ja tallennetaan virheet
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_weighted": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall_weighted": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_score_weighted": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1_score_macro": f1_score(y_true, y_pred, average="macro", zero_division=0), # Lisätty macro-F1
        "invalid_responses": errors, # Lisätty hylättyjen API-vastausten määrä
        "total_evaluated": len(y_true) # Kuinka monta hyväksyttyä riviä arvioitiin
    }

    # Tulostetaan Scikit-learnin valmis raportti
    print(classification_report(y_true, y_pred, labels=labels_order, zero_division=0))

    # Tallennetaan numeeriset tulokset
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"{model_name}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=4)

    # Sekaannusmatriisin luonti ja tallennus
    cm = confusion_matrix(y_true, y_pred, labels=labels_order)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_order, yticklabels=labels_order)
    plt.title(f"Confusion Matrix: {model_name}")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    
    plot_path = os.path.join(RESULTS_DIR, f"{model_name}_confusion_matrix.png")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()
    
    print(f"Sekaannusmatriisi tallennettu: {plot_path}")
    return metrics