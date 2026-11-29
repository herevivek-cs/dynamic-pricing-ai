import subprocess
import sys

STEPS = [
    ("1. Initializing Local SQLite Warehouse", ["python", "db/init_local.py"]),
    ("2. Ingesting Live Weather, Holidays & Retail Sales", ["python", "ingestion/fetch_pipeline.py"]),
    ("3. Building Gold Feature Store & Elasticity Stats", ["python", "features/build_features.py"]),
    ("4. Training LightGBM & Optimizing SKU Prices", ["python", "models/train_and_optimize.py"]),
]


def main():
    for label, cmd in STEPS:
        print(f"\n=== {label} ===")
        res = subprocess.run(cmd)
        if res.returncode != 0:
            print(f"Pipeline failed at: {label}")
            sys.exit(res.returncode)
    print("\nPipeline complete! Start the API & Dashboard with:")
    print("  uvicorn api.main:app --host 127.0.0.1 --port 8000")


if __name__ == "__main__":
    main()
