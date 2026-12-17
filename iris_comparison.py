import os
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    iris = load_iris()
    X, y = iris.data, iris.target
    target_names = iris.target_names

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr)
    X_te_sc = scaler.transform(X_te)
    X_all_sc = scaler.transform(X)

    models = {
        "Decision Tree": DecisionTreeClassifier(max_depth=3, random_state=0),
        "k-NN (k=5)": KNeighborsClassifier(n_neighbors=5),
        "MLP (64, 32)": MLPClassifier(
            hidden_layer_sizes=(64, 32), max_iter=1000, random_state=42
        ),
    }

    print("=== 5-FOLD CROSS-VALIDATION (Toàn bộ tập dữ liệu đã chuẩn hóa) ===")
    for name, model in models.items():
        scores = cross_val_score(model, X_all_sc, y, cv=5)
        print(f"{name:15s}: {scores.mean():.4f} ± {scores.std():.4f}")

    os.makedirs("results", exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    print("\n=== ĐÁNH GIÁ TRÊN TẬP KIỂM TRA (30% = 45 mẫu) ===")
    for ax, (name, model) in zip(axes, models.items()):
        model.fit(X_tr_sc, y_tr)
        pred = model.predict(X_te_sc)
        acc = accuracy_score(y_te, pred)
        cm = confusion_matrix(y_te, pred)

        print(f"\n--- {name} ---")
        print(f"Accuracy: {acc:.4f} ({int(round(acc * len(y_te)))}/{len(y_te)} mẫu đúng)")
        print("Confusion Matrix:")
        print(cm)
        print("Classification Report:")
        print(classification_report(y_te, pred, target_names=target_names, digits=4))

        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=target_names)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(f"{name}\nAccuracy: {acc:.3f}")

    plt.tight_layout()
    out_img = os.path.join("results", "confusion_matrices.png")
    plt.savefig(out_img, dpi=150)
    print(f"\nĐã lưu biểu đồ ma trận nhầm lẫn tại: {out_img}")


if __name__ == "__main__":
    main()
