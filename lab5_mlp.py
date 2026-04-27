import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neural_network import MLPClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay


def generate_and_load_data():
    np.random.seed(42)
    X = np.random.randint(0, 2, size=(1000, 12))
    Y = np.random.randint(0, 2, size=(1000, 2))

    np.savetxt('dataIn.txt', X, fmt='%d')
    np.savetxt('dataOut.txt', Y, fmt='%d')

    X_loaded = np.loadtxt('dataIn.txt')
    Y_loaded = np.loadtxt('dataOut.txt')

    if X_loaded.ndim == 1:
        X_loaded = X_loaded.reshape(1, -1)
    if Y_loaded.ndim == 1:
        Y_loaded = Y_loaded.reshape(1, -1)

    y = np.argmax(Y_loaded, axis=1)

    return X_loaded, y


def main():
    X, y = generate_and_load_data()

    print("Размер X:", X.shape)
    print("Размер y:", y.shape)
    print("Количество объектов по классам:", np.bincount(y))

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    mlp = MLPClassifier(
        hidden_layer_sizes=(16,),
        activation="logistic",
        solver="adam",
        max_iter=1000,
        random_state=42,
    )

    mlp.fit(X_train_scaled, y_train)
    y_pred_mlp = mlp.predict(X_test_scaled)
    mlp_accuracy = accuracy_score(y_test, y_pred_mlp)

    print("\nMLP accuracy:", round(mlp_accuracy, 4))
    print("\nОтчет по MLP:")
    print(classification_report(y_test, y_pred_mlp, digits=4))

    cm = confusion_matrix(y_test, y_pred_mlp)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Правящая партия", "Оппозиция"])
    disp.plot()
    plt.title("Матрица ошибок для MLP")
    plt.tight_layout()
    plt.savefig("confusion_matrix_mlp.png", dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(mlp.loss_curve_)
    plt.xlabel("Итерация")
    plt.ylabel("Loss")
    plt.title("Изменение функции ошибки при обучении MLP")
    plt.tight_layout()
    plt.savefig("loss_curve_mlp.png", dpi=150)
    plt.close()

    # Сравнение с другими моделями
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred_lr = lr.predict(X_test_scaled)
    lr_accuracy = accuracy_score(y_test, y_pred_lr)

    rf = RandomForestClassifier(n_estimators=200, random_state=42)
    rf.fit(X_train, y_train)
    y_pred_rf = rf.predict(X_test)
    rf_accuracy = accuracy_score(y_test, y_pred_rf)

    print("Logistic Regression accuracy:", round(lr_accuracy, 4))
    print("Random Forest accuracy:", round(rf_accuracy, 4))

    model_names = ["MLP", "LogReg", "RandomForest"]
    model_scores = [mlp_accuracy, lr_accuracy, rf_accuracy]
    plt.figure(figsize=(8, 5))
    plt.bar(model_names, model_scores)
    plt.ylim(0, 1)
    plt.xlabel("Модель")
    plt.ylabel("Accuracy")
    plt.title("Сравнение качества моделей")
    plt.tight_layout()
    plt.savefig("model_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()