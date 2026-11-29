"""Training runner script for EEAT Content Quality Classifiers."""

import logging
import sys
from pathlib import Path

import pandas as pd

# Add project root to sys.path
BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from scripts.build_dataset import build_complete_dataset
from src.eeat_model import train_and_compare_models

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def main():
    """Main training workflow."""
    dataset_path = BASE_DIR / "data" / "processed" / "dataset.csv"
    results_dir = BASE_DIR / "results"
    models_dir = BASE_DIR / "models"

    if not dataset_path.exists():
        logger.info(f"Dataset not found at {dataset_path}. Building dataset first...")
        df = build_complete_dataset(target_total_rows=700)
    else:
        logger.info(f"Loading existing dataset from {dataset_path}...")
        df = pd.read_csv(dataset_path)

    logger.info(f"Dataset shape: {df.shape}")
    logger.info(f"Class counts:\n{df['label'].value_counts()}")
    logger.info(f"Source distribution:\n{df['source'].value_counts()}")

    # Train, evaluate, tune and save models & artifacts
    logger.info("Initiating model training and comparative benchmarking...")
    training_results = train_and_compare_models(
        df=df,
        results_dir=results_dir,
        models_dir=models_dir,
        random_state=42,
    )

    print("\n" + "=" * 80)
    print("           PRACTICAL SEO ASSISTANT - MODEL TRAINING SUMMARY")
    print("=" * 80)
    print("\nModel Comparison Results (Stratified 5-Fold Cross-Validation & Test Set):")
    print(training_results["comparison_table"].to_string(index=False))
    print("\n" + "-" * 80)
    best = training_results["final_metrics"]
    print(f"Top Performing Model: {best['best_model_name']}")
    print(f"Best Hyperparameters: {best['best_params']}")
    print(f"Test Accuracy:        {best['accuracy'] * 100:.2f}%")
    print(f"Test Precision:       {best['precision'] * 100:.2f}%")
    print(f"Test Recall:          {best['recall'] * 100:.2f}%")
    print(f"Test F1 Score:        {best['f1'] * 100:.2f}%")
    print(f"Test ROC-AUC:         {best['roc_auc']:.4f}")
    print("\nGenerated Artifacts:")
    print(f" - Model file:       {training_results['model_path']}")
    for p in training_results["plots"]:
        print(f" - Plot saved:       {p}")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
