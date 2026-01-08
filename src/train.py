"""
Model Training Pipeline
========================
Complete training pipeline with versioning, hyperparameter tuning, and MLflow tracking.

Usage:
    python src/train.py                                    # Train with defaults
    python src/train.py --version 1.1.0                   # Specify version
    python src/train.py --model xgboost                   # Use different model
    python src/train.py --tune                            # Hyperparameter tuning
    python src/train.py --no-mlflow                       # Disable MLflow
"""

import sys
import json
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

import polars as pl
import numpy as np
import joblib
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import PDFPreprocessingPipeline

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelTrainer:
    """
    Complete model training pipeline with versioning and MLflow tracking.
    """

    SUPPORTED_MODELS = {
        'random_forest': RandomForestClassifier,
        'gradient_boosting': GradientBoostingClassifier,
    }

    def __init__(
        self,
        model_version: str = "1.0.0",
        model_type: str = "random_forest",
        use_mlflow: bool = True
    ):
        """
        Initialize trainer.

        Args:
            model_version: Version string (e.g., "1.1.0")
            model_type: Model algorithm to use
            use_mlflow: Whether to use MLflow for experiment tracking
        """
        self.model_version = model_version
        self.model_type = model_type
        self.use_mlflow = use_mlflow

        self.model_dir = Path(f"models/v{model_version}")
        self.pipeline = PDFPreprocessingPipeline()

        # MLflow setup
        self.mlflow = None
        if use_mlflow:
            try:
                import mlflow
                self.mlflow = mlflow
                mlflow.set_experiment("trap4phishing-training")
                logger.info("MLflow tracking enabled")
            except ImportError:
                logger.warning("MLflow not installed. Install with: pip install mlflow")
                self.use_mlflow = False

    def load_data(self, dataset_path: str) -> Tuple[pl.DataFrame, Dict]:
        """Load and preprocess dataset."""
        logger.info(f"Loading dataset from {dataset_path}...")
        df = pl.read_csv(dataset_path)

        stats = {
            "total_samples": len(df),
            "benign_samples": int((df['label'] == 0).sum()),
            "malicious_samples": int((df['label'] == 1).sum()),
            "balance_ratio": float((df['label'] == 1).sum() / len(df))
        }

        logger.info(f"  Total samples: {stats['total_samples']}")
        logger.info(f"  Benign: {stats['benign_samples']} ({100 - stats['balance_ratio']*100:.1f}%)")
        logger.info(f"  Malicious: {stats['malicious_samples']} ({stats['balance_ratio']*100:.1f}%)")

        return df, stats

    def preprocess_data(self, df: pl.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """Apply preprocessing pipeline."""
        logger.info("Applying preprocessing pipeline...")
        df_processed = self.pipeline.transform_dataframe(df)

        logger.info(f"  Features after preprocessing: {len(df_processed.columns) - 1}")

        # Convert to numpy
        X = df_processed.drop("label").fill_null(0).to_numpy()
        y = df_processed["label"].to_numpy()

        return X, y

    def split_data(
        self,
        X: np.ndarray,
        y: np.ndarray,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Split data into train and test sets."""
        logger.info(f"Splitting data (test_size={test_size})...")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y
        )

        logger.info(f"  Training samples: {len(X_train)}")
        logger.info(f"  Test samples: {len(X_test)}")

        return X_train, X_test, y_train, y_test

    def train_model(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        hyperparameters: Optional[Dict] = None
    ):
        """Train the model."""
        logger.info(f"Training {self.model_type} model...")

        # Default hyperparameters
        if hyperparameters is None:
            if self.model_type == 'random_forest':
                hyperparameters = {
                    'n_estimators': 100,
                    'random_state': 42,
                    'n_jobs': -1,
                    'verbose': 0
                }
            elif self.model_type == 'gradient_boosting':
                hyperparameters = {
                    'n_estimators': 100,
                    'random_state': 42,
                    'verbose': 0
                }

        # Get model class
        ModelClass = self.SUPPORTED_MODELS[self.model_type]
        model = ModelClass(**hyperparameters)

        # Train
        model.fit(X_train, y_train)
        logger.info("  Training complete!")

        return model, hyperparameters

    def tune_hyperparameters(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray
    ) -> Tuple[object, Dict]:
        """Hyperparameter tuning with GridSearchCV."""
        logger.info("Starting hyperparameter tuning...")

        # Define parameter grids
        if self.model_type == 'random_forest':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            }
        elif self.model_type == 'gradient_boosting':
            param_grid = {
                'n_estimators': [50, 100, 200],
                'max_depth': [3, 5, 7],
                'learning_rate': [0.01, 0.1, 0.2]
            }

        ModelClass = self.SUPPORTED_MODELS[self.model_type]
        base_model = ModelClass(random_state=42)

        # Grid search
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=5,
            scoring='f1',
            n_jobs=-1,
            verbose=1
        )

        grid_search.fit(X_train, y_train)

        logger.info(f"  Best parameters: {grid_search.best_params_}")
        logger.info(f"  Best CV score: {grid_search.best_score_:.4f}")

        return grid_search.best_estimator_, grid_search.best_params_

    def evaluate_model(
        self,
        model,
        X_test: np.ndarray,
        y_test: np.ndarray
    ) -> Dict:
        """Evaluate model performance."""
        logger.info("Evaluating model on test set...")

        y_pred = model.predict(X_test)

        metrics = {
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred)),
            'recall': float(recall_score(y_test, y_pred)),
            'f1_score': float(f1_score(y_test, y_pred))
        }

        logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        logger.info(f"  Precision: {metrics['precision']:.4f}")
        logger.info(f"  Recall:    {metrics['recall']:.4f}")
        logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")

        # Detailed classification report
        logger.info("\n" + classification_report(
            y_test, y_pred,
            target_names=["Benign", "Malicious"]
        ))

        # Confusion matrix
        cm = confusion_matrix(y_test, y_pred)
        metrics['confusion_matrix'] = cm.tolist()

        return metrics

    def save_model(
        self,
        model,
        hyperparameters: Dict,
        metrics: Dict,
        dataset_stats: Dict
    ):
        """Save model and artifacts."""
        logger.info(f"Saving model to {self.model_dir}...")

        # Create directory
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Save model
        model_path = self.model_dir / "model.joblib"
        joblib.dump(model, model_path)
        logger.info(f"  Model saved: {model_path}")

        # Save feature names
        features_path = self.model_dir / "features.json"
        with open(features_path, "w") as f:
            json.dump(self.pipeline.get_feature_names(), f, indent=2)
        logger.info(f"  Features saved: {features_path}")

        # Save metadata
        metadata = {
            "version": self.model_version,
            "training_date": datetime.now().isoformat(),
            "model_type": self.model_type,
            "hyperparameters": hyperparameters,
            "metrics": metrics,
            "dataset_stats": dataset_stats,
            "features_count": len(self.pipeline.get_feature_names()),
            "preprocessing": {
                "feature_engineering": [
                    "stream_density",
                    "action_density",
                    "structure_density",
                    "visible_content_ratio",
                    "stream_integrity_delta"
                ],
                "variance_removed": list(self.pipeline.selector.VARIANCE_REMOVED),
                "pearson_removed": list(self.pipeline.selector.PEARSON_REMOVED),
                "target_corr_removed": list(self.pipeline.selector.TARGET_CORR_REMOVED)
            }
        }

        metadata_path = self.model_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"  Metadata saved: {metadata_path}")

        return metadata

    def train_pipeline(
        self,
        dataset_path: str = "datasets/PDF_All_features.csv",
        test_size: float = 0.2,
        tune: bool = False
    ) -> Dict:
        """
        Complete training pipeline.

        Args:
            dataset_path: Path to training dataset
            test_size: Proportion of data for testing
            tune: Whether to perform hyperparameter tuning

        Returns:
            Dictionary with training results and metadata
        """
        # Start MLflow run
        if self.use_mlflow:
            self.mlflow.start_run(run_name=f"v{self.model_version}")

        try:
            # 1. Load data
            df, dataset_stats = self.load_data(dataset_path)

            # 2. Preprocess
            X, y = self.preprocess_data(df)

            # 3. Split
            X_train, X_test, y_train, y_test = self.split_data(X, y, test_size)

            # 4. Train or tune
            if tune:
                model, hyperparameters = self.tune_hyperparameters(X_train, y_train)
            else:
                model, hyperparameters = self.train_model(X_train, y_train)

            # 5. Evaluate
            metrics = self.evaluate_model(model, X_test, y_test)

            # 6. Save
            metadata = self.save_model(model, hyperparameters, metrics, dataset_stats)

            # Log to MLflow
            if self.use_mlflow:
                self.mlflow.log_params(hyperparameters)
                self.mlflow.log_metrics(metrics)
                self.mlflow.log_param("model_version", self.model_version)
                self.mlflow.log_param("model_type", self.model_type)
                self.mlflow.sklearn.log_model(model, "model")

            logger.info("\n" + "=" * 80)
            logger.info("Training complete!")
            logger.info("=" * 80)
            logger.info(f"Model version: {self.model_version}")
            logger.info(f"Model directory: {self.model_dir}")
            logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
            logger.info("=" * 80)

            return metadata

        finally:
            if self.use_mlflow:
                self.mlflow.end_run()


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Train PDF phishing detection model",
        epilog="Example: python src/train.py --version 1.1.0 --model random_forest"
    )
    parser.add_argument(
        "--dataset",
        "-d",
        default="datasets/PDF_All_features.csv",
        help="Path to training dataset CSV"
    )
    parser.add_argument(
        "--version",
        "-v",
        default="1.0.0",
        help="Model version (e.g., 1.1.0)"
    )
    parser.add_argument(
        "--model",
        "-m",
        choices=['random_forest', 'gradient_boosting'],
        default='random_forest',
        help="Model algorithm to use"
    )
    parser.add_argument(
        "--test-size",
        "-t",
        type=float,
        default=0.2,
        help="Test set size (default: 0.2)"
    )
    parser.add_argument(
        "--tune",
        action="store_true",
        help="Perform hyperparameter tuning (slower)"
    )
    parser.add_argument(
        "--no-mlflow",
        action="store_true",
        help="Disable MLflow tracking"
    )

    args = parser.parse_args()

    # Initialize trainer
    trainer = ModelTrainer(
        model_version=args.version,
        model_type=args.model,
        use_mlflow=not args.no_mlflow
    )

    # Run training pipeline
    try:
        metadata = trainer.train_pipeline(
            dataset_path=args.dataset,
            test_size=args.test_size,
            tune=args.tune
        )

        logger.info("\nYou can now use this model with:")
        logger.info(f"  python src/predict.py document.pdf --version {args.version}")

        sys.exit(0)

    except Exception as e:
        logger.error(f"Training failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
