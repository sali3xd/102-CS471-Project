from pathlib import Path
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from ucimlrepo import fetch_ucirepo



DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
LOCAL_CSV = DATA_DIR / "cleveland_heart.csv"


def load_heart_data() -> pd.DataFrame:
    if LOCAL_CSV.exists():
        return pd.read_csv(LOCAL_CSV)

    heart = fetch_ucirepo(id=45)
    df = pd.concat([heart.data.features, heart.data.targets], axis=1)
    df.to_csv(LOCAL_CSV, index=False)
    return df


#===========================================================


PLOTS_DIR = Path("plots")
PLOTS_DIR.mkdir(exist_ok=True)


def save_eda_plots(df: pd.DataFrame) -> None:
    sns.set_theme(style="whitegrid")

    # 1. Class distribution plot (Slide 3)
    fig, ax = plt.subplots(figsize=(6, 4))
    counts = df["target"].value_counts().sort_index()
    bars = ax.bar(["No Disease (0)", "Heart Disease (1)"], counts.values, color=["#4C72B0", "#DD8452"])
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
    sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax, annot_kws={"size": 8})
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


#=======================================================================



def main() -> None:
    df = load_heart_data()

    # Standardize target to binary (0 = no disease, 1 = disease present)
    target_col = "num" if "num" in df.columns else df.columns[-1]
    df["target"] = (df[target_col] > 0).astype(int)

    save_eda_plots(df)

    print(f"Shape: {df.shape}")
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nBinary target distribution:\n", df["target"].value_counts())


if __name__ == "__main__":
    main()