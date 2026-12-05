
from pathlib import Path

from sklearn.datasets import fetch_openml


def download_data():
    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "raw" / "ames_housing.csv"

    data_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = fetch_openml(
        data_id=42165,
        as_frame=True
    )

    df = dataset.frame

    df.to_csv(data_path, index=False)

    print(f"Dataset saved to: {data_path}")
    print(f"Number of rows: {df.shape[0]}")
    print(f"Number of columns: {df.shape[1]}")

    print("\nFirst five rows:")
    print(df.head())


if __name__ == "__main__":
    download_data()
