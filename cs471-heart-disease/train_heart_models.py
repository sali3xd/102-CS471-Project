from pathlib import Path
import pandas as pd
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


def main() -> None:
    df = load_heart_data()

    # Standardize target to binary (0 = no disease, 1 = disease present)
    target_col = "num" if "num" in df.columns else df.columns[-1]
    df["target"] = (df[target_col] > 0).astype(int)

    print(f"Shape: {df.shape}")
    print("\nMissing values per column:\n", df.isna().sum())
    print("\nBinary target distribution:\n", df["target"].value_counts())


if __name__ == "__main__":
    main()