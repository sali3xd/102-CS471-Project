from sklearn.neighbors import KNeighborsClassifier
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, plot_tree
from ucimlrepo import fetch_ucirepo

DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
LOCAL_CSV = DATA_DIR / "cleveland_heart.csv"

PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


def load_heart_data() -> pd.DataFrame:
    if LOCAL_CSV.exists():
        return pd.read_csv(LOCAL_CSV)

    heart = fetch_ucirepo(id=45)
    df = pd.concat([heart.data.features, heart.data.targets], axis=1)
    df.to_csv(LOCAL_CSV, index=False)
    return df


def save_eda_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Class distribution plot (Slide 3)
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["target"].value_counts().sort_index()
    bars = ax.bar(
        ["No Disease (0)", "Heart Disease (1)"],
        counts.values,
        color=["#4C72B0", "#DD8452"],
    )
    ax.set_title("Heart Disease Target Distribution (n = 303)")
    ax.set_ylabel("Number of Patients")
    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + 3,
            f"{int(height)} ({height / len(df):.1%})",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "class_distribution.png", dpi=200)
    plt.close(fig)

    # 2. Correlation heatmap across numeric columns (Slides 4-5)
    numeric_df = df.drop(columns=["num"], errors="ignore").select_dtypes(include="number")
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        numeric_df.corr(),
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        ax=ax,
        annot_kws={"size": 8},
    )
    ax.set_title("Feature Correlation Heatmap")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "correlation_heatmap.png", dpi=200)
    plt.close(fig)

    # 3. Key clinical feature distributions by target class (Slides 4-5)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    sns.boxplot(
        data=df,
        x="target",
        y="thalach",
        hue="target",
        legend=False,
        ax=axes[0],
        palette=["#4C72B0", "#DD8452"],
    )
    axes[0].set_xticks([0, 1])
    axes[0].set_xticklabels(["No Disease (0)", "Heart Disease (1)"])
    axes[0].set_title("Max Heart Rate (thalach) by Target")
    axes[0].set_xlabel("")
    axes[0].set_ylabel("Max Heart Rate Achieved")

    sns.boxplot(
        data=df,
        x="target",
        y="oldpeak",
        hue="target",
        legend=False,
        ax=axes[1],
        palette=["#4C72B0", "#DD8452"],
    )
    axes[1].set_xticks([0, 1])
    axes[1].set_xticklabels(["No Disease (0)", "Heart Disease (1)"])
    axes[1].set_title("ST Depression (oldpeak) by Target")
    axes[1].set_xlabel("")
    axes[1].set_ylabel("ST Depression Induced by Exercise")

    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "clinical_feature_boxplots.png", dpi=200)
    plt.close(fig)


def prepare_splits(df: pd.DataFrame, random_state: int = 42) -> dict:
    X = df.drop(columns=["num", "target"], errors="ignore")
    y = df["target"]

    # 70% train, 15% validation, 15% test (stratified)
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=random_state
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.1765,  # ~0.15 / 0.85 of total dataset
        stratify=y_train_val,
        random_state=random_state,
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(
        imputer.fit_transform(X_train), columns=X.columns, index=X_train.index
    )
    X_val_imp = pd.DataFrame(
        imputer.transform(X_val), columns=X.columns, index=X_val.index
    )

    # Combined train + val for final model retraining (Assignment 4 pattern)
    X_train_val_raw = pd.concat([X_train, X_val], axis=0)
    y_train_val_comb = pd.concat([y_train, y_val], axis=0)

    final_imputer = SimpleImputer(strategy="median")
    X_train_val_imp = pd.DataFrame(
        final_imputer.fit_transform(X_train_val_raw),
        columns=X.columns,
        index=X_train_val_raw.index,
    )
    X_test_final_imp = pd.DataFrame(
        final_imputer.transform(X_test), columns=X.columns, index=X_test.index
    )

    # Scaled versions (fitted on train only, and on train+val for final eval)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_imp)
    X_val_scaled = scaler.transform(X_val_imp)

    final_scaler = StandardScaler()
    X_train_val_scaled = final_scaler.fit_transform(X_train_val_imp)
    X_test_scaled = final_scaler.transform(X_test_final_imp)

    return {
        "X_train": X_train_imp,
        "y_train": y_train,
        "X_val": X_val_imp,
        "y_val": y_val,
        "X_test_final": X_test_final_imp,
        "y_test": y_test,
        "X_train_val": X_train_val_imp,
        "y_train_val": y_train_val_comb,
        "X_train_scaled": X_train_scaled,
        "X_val_scaled": X_val_scaled,
        "X_train_val_scaled": X_train_val_scaled,
        "X_test_scaled": X_test_scaled,
    }


def run_decision_tree_workflow(df: pd.DataFrame, random_state: int = 42) -> None:
    splits = prepare_splits(df, random_state=random_state)
    X_train, y_train = splits["X_train"], splits["y_train"]
    X_val, y_val = splits["X_val"], splits["y_val"]
    X_train_val, y_train_val = splits["X_train_val"], splits["y_train_val"]
    X_test_final, y_test = splits["X_test_final"], splits["y_test"]

    max_depth_values = list(range(1, 11))
    min_samples_leaf_values = [1, 2, 5, 10]

    train_scores = []
    val_scores = []
    best_score = -1.0
    best_params = {"max_depth": 3, "min_samples_leaf": 1}

    # Track train vs validation accuracy across max_depth (with min_samples_leaf=1)
    for depth in max_depth_values:
        dt_depth = DecisionTreeClassifier(
            max_depth=depth, min_samples_leaf=1, random_state=random_state
        )
        dt_depth.fit(X_train, y_train)
        train_scores.append(accuracy_score(y_train, dt_depth.predict(X_train)))
        val_scores.append(accuracy_score(y_val, dt_depth.predict(X_val)))

    # Grid search over max_depth and min_samples_leaf on validation set
    for depth in max_depth_values:
        for min_leaf in min_samples_leaf_values:
            model = DecisionTreeClassifier(
                max_depth=depth, min_samples_leaf=min_leaf, random_state=random_state
            )
            model.fit(X_train, y_train)
            val_preds = model.predict(X_val)
            val_recall = recall_score(y_val, val_preds)
            val_acc = accuracy_score(y_val, val_preds)
            combined_metric = 0.6 * val_recall + 0.4 * val_acc
            if combined_metric > best_score:
                best_score = combined_metric
                best_params = {"max_depth": depth, "min_samples_leaf": min_leaf}

    # Save hyperparameter tuning plot (Slides 9-10)
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(max_depth_values, train_scores, marker="o", label="Train Accuracy")
    ax.plot(max_depth_values, val_scores, marker="s", label="Validation Accuracy")
    ax.set_title("Decision Tree Hyperparameter Tuning (max_depth)")
    ax.set_xlabel("max_depth")
    ax.set_ylabel("Accuracy")
    ax.set_xticks(max_depth_values)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "dt_tuning_curve.png", dpi=200)
    plt.close(fig)

    # Retrain on combined train + validation set and evaluate on test set (Slide 11)
    final_dt = DecisionTreeClassifier(**best_params, random_state=random_state)
    final_dt.fit(X_train_val, y_train_val)

    train_val_preds = final_dt.predict(X_train_val)
    train_val_probs = final_dt.predict_proba(X_train_val)[:, 1]
    test_preds = final_dt.predict(X_test_final)
    test_probs = final_dt.predict_proba(X_test_final)[:, 1]

    print("\n=== Model 1: Decision Tree ===")
    print("Best Hyperparameters:", best_params)
    print(f"Train+Val Accuracy: {accuracy_score(y_train_val, train_val_preds):.4f}")
    print(f"Train+Val Recall:   {recall_score(y_train_val, train_val_preds):.4f}")
    print(f"Train+Val ROC-AUC:  {roc_auc_score(y_train_val, train_val_probs):.4f}")
    print(f"Test Accuracy:      {accuracy_score(y_test, test_preds):.4f}")
    print(f"Test Recall:        {recall_score(y_test, test_preds):.4f}")
    print(f"Test ROC-AUC:       {roc_auc_score(y_test, test_probs):.4f}")
    print("\nTest Classification Report:\n", classification_report(y_test, test_preds))
    print(
        "Test Confusion Matrix:\n",
        pd.crosstab(
            pd.Series(y_test.to_numpy(), name="Actual"),
            pd.Series(test_preds, name="Predicted"),
        ),
    )

    # Save confusion matrix and pruned tree visual
    fig, ax = plt.subplots(figsize=(5, 4.5))
    ConfusionMatrixDisplay.from_predictions(y_test, test_preds, ax=ax, cmap="Blues")
    ax.set_title("Decision Tree Test Confusion Matrix")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "dt_confusion_matrix.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(14, 6))
    plot_tree(
        final_dt,
        feature_names=list(X_train.columns),
        class_names=["No Disease", "Disease"],
        filled=True,
        rounded=True,
        fontsize=8,
        ax=ax,
    )
    ax.set_title("Tuned Decision Tree Structure")
    plt.tight_layout()
    fig.savefig(PLOTS_DIR / "dt_tree_structure.png", dpi=200)
    plt.close(fig)




def run_knn_workflow(df: pd.DataFrame, random_state: int = 42) -> dict:
        splits = prepare_splits(df, random_state=random_state)
        X_train_s, y_train = splits["X_train_scaled"], splits["y_train"]
        X_val_s, y_val = splits["X_val_scaled"], splits["y_val"]
        X_train_val_s, y_train_val = splits["X_train_val_scaled"], splits["y_train_val"]
        X_test_s, y_test = splits["X_test_scaled"], splits["y_test"]

        k_values = list(range(1, 22, 2))  # odd values avoid tie votes in binary classification
        metrics_to_try = ["euclidean", "manhattan"]

        best_score = -1.0
        best_params = {"n_neighbors": 5, "metric": "euclidean"}

        val_curves = {metric: [] for metric in metrics_to_try}

        for metric in metrics_to_try:
            for k in k_values:
                knn = KNeighborsClassifier(n_neighbors=k, metric=metric)
                knn.fit(X_train_s, y_train)
                val_preds = knn.predict(X_val_s)
                val_acc = accuracy_score(y_val, val_preds)
                val_recall = recall_score(y_val, val_preds)
                val_curves[metric].append(val_acc)

                combined_metric = 0.6 * val_recall + 0.4 * val_acc
                if combined_metric > best_score:
                    best_score = combined_metric
                    best_params = {"n_neighbors": k, "metric": metric}

        # Save KNN hyperparameter tuning plot (Slides 12-13)
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for metric in metrics_to_try:
            ax.plot(k_values, val_curves[metric], marker="o", label=f"Val Accuracy ({metric})")
        ax.set_title("KNN Hyperparameter Tuning (k and Distance Metric)")
        ax.set_xlabel("n_neighbors (k)")
        ax.set_ylabel("Validation Accuracy")
        ax.set_xticks(k_values)
        ax.legend()
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / "knn_tuning_curve.png", dpi=200)
        plt.close(fig)

        # Retrain on combined train + validation set and evaluate on test set (Slide 14)
        final_knn = KNeighborsClassifier(**best_params)
        final_knn.fit(X_train_val_s, y_train_val)

        train_val_preds = final_knn.predict(X_train_val_s)
        train_val_probs = final_knn.predict_proba(X_train_val_s)[:, 1]
        test_preds = final_knn.predict(X_test_s)
        test_probs = final_knn.predict_proba(X_test_s)[:, 1]

        test_acc = accuracy_score(y_test, test_preds)
        test_recall = recall_score(y_test, test_preds)
        test_auc = roc_auc_score(y_test, test_probs)

        print("\n=== Model 2: K-Nearest Neighbors (KNN) ===")
        print("Best Hyperparameters:", best_params)
        print(f"Train+Val Accuracy: {accuracy_score(y_train_val, train_val_preds):.4f}")
        print(f"Train+Val Recall:   {recall_score(y_train_val, train_val_preds):.4f}")
        print(f"Train+Val ROC-AUC:  {roc_auc_score(y_train_val, train_val_probs):.4f}")
        print(f"Test Accuracy:      {test_acc:.4f}")
        print(f"Test Recall:        {test_recall:.4f}")
        print(f"Test ROC-AUC:       {test_auc:.4f}")
        print("\nTest Classification Report:\n", classification_report(y_test, test_preds))
        print(
            "Test Confusion Matrix:\n",
            pd.crosstab(
                pd.Series(y_test.to_numpy(), name="Actual"),
                pd.Series(test_preds, name="Predicted"),
            ),
        )

        fig, ax = plt.subplots(figsize=(5, 4.5))
        ConfusionMatrixDisplay.from_predictions(y_test, test_preds, ax=ax, cmap="Oranges")
        ax.set_title("KNN Test Confusion Matrix")
        plt.tight_layout()
        fig.savefig(PLOTS_DIR / "knn_confusion_matrix.png", dpi=200)
        plt.close(fig)

        return {
            "model": "KNN",
            "best_params": str(best_params),
            "test_accuracy": test_acc,
            "test_recall": test_recall,
            "test_roc_auc": test_auc,
        }




def main() -> None:
    df = load_heart_data()

    # Standardize target to binary (0 = no disease, 1 = disease present)
    target_col = "num" if "num" in df.columns else df.columns[-1]
    df["target"] = (df[target_col] > 0).astype(int)

    save_eda_plots(df)
    run_decision_tree_workflow(df)
    run_knn_workflow(df)

    print(f"\nShape: {df.shape}")
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nBinary target distribution:\n", df["target"].value_counts())


if __name__ == "__main__":
    main()