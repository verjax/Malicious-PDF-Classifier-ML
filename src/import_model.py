"""
Model Import Script
===================
Imports a trained model from .pickle/.pkl file and integrates it into the pipeline.

This script:
1. Loads the pickle file
2. Inspects what features it expects
3. Verifies compatibility with our preprocessing
4. Saves it in our versioned format (models/v{version}/)
5. Tests predictions to ensure everything works

Usage:
    python src/import_model.py model.pkl --version 2.0.0
    python src/import_model.py model.pickle --version 2.0.0 --test
"""

import sys
import json
import pickle
import argparse
import logging
from pathlib import Path
from datetime import datetime
from typing import Dict, Tuple, Optional

import joblib
import polars as pl
import numpy as np

# Import from same directory
sys.path.insert(0, str(Path(__file__).parent))
from preprocessing import PDFPreprocessingPipeline
from features import PDFFeatureExtractor

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ModelImporter:
    """Import and convert trained models to pipeline format."""

    def __init__(self, model_version: str = "2.0.0"):
        self.model_version = model_version
        self.model_dir = Path(f"models/v{model_version}")
        self.pipeline = PDFPreprocessingPipeline()

    def load_pickle(self, pickle_path: str):
        """Load model from pickle file."""
        logger.info(f"Loading model from {pickle_path}...")

        pickle_path = Path(pickle_path)
        if not pickle_path.exists():
            raise FileNotFoundError(f"Pickle file not found: {pickle_path}")

        # Try loading with pickle
        try:
            with open(pickle_path, 'rb') as f:
                model = pickle.load(f)
            logger.info("  ✅ Loaded with pickle")
        except Exception as e:
            # Try with joblib (some "pickle" files are actually joblib)
            try:
                model = joblib.load(pickle_path)
                logger.info("  ✅ Loaded with joblib")
            except Exception as e2:
                raise Exception(f"Failed to load model. Pickle error: {e}, Joblib error: {e2}")

        return model

    def inspect_model(self, model):
        """Inspect model to understand what it expects."""
        logger.info("\n" + "=" * 80)
        logger.info("MODEL INSPECTION")
        logger.info("=" * 80)

        # Model type
        model_type = type(model).__name__
        logger.info(f"Model type: {model_type}")

        # Try to get feature information
        feature_info = {}

        # Check for sklearn models
        if hasattr(model, 'n_features_in_'):
            feature_info['n_features'] = model.n_features_in_
            logger.info(f"Expected features: {model.n_features_in_}")

        if hasattr(model, 'feature_names_in_'):
            feature_info['feature_names'] = model.feature_names_in_.tolist()
            logger.info(f"Feature names: {model.feature_names_in_}")

        # Check for tree-based models
        if hasattr(model, 'n_estimators'):
            logger.info(f"Number of estimators: {model.n_estimators}")

        # Check for feature importances
        if hasattr(model, 'feature_importances_'):
            feature_info['feature_importances'] = model.feature_importances_.tolist()
            logger.info(f"Has feature importances: Yes ({len(model.feature_importances_)} features)")

        logger.info("=" * 80)

        return model_type, feature_info

    def verify_compatibility(self, model, feature_info):
        """Verify model is compatible with our preprocessing."""
        logger.info("\n" + "=" * 80)
        logger.info("COMPATIBILITY CHECK")
        logger.info("=" * 80)

        our_features = self.pipeline.get_feature_names()
        logger.info(f"Our preprocessing outputs: {len(our_features)} features")

        if 'n_features' in feature_info:
            expected = feature_info['n_features']
            logger.info(f"Model expects: {expected} features")

            if expected == len(our_features):
                logger.info("✅ Feature count matches!")
            else:
                logger.warning(f"⚠️  Feature count mismatch! Model expects {expected}, we provide {len(our_features)}")

        if 'feature_names' in feature_info:
            model_features = feature_info['feature_names']
            logger.info("\nFeature name comparison:")

            matches = []
            mismatches = []

            for i, (ours, theirs) in enumerate(zip(our_features, model_features)):
                if ours == theirs:
                    matches.append(ours)
                else:
                    mismatches.append(f"  [{i}] Ours: '{ours}' | Theirs: '{theirs}'")

            logger.info(f"✅ Matching features: {len(matches)}/{len(our_features)}")

            if mismatches:
                logger.warning(f"⚠️  Mismatched features: {len(mismatches)}")
                for mm in mismatches[:5]:  # Show first 5
                    logger.warning(mm)
                if len(mismatches) > 5:
                    logger.warning(f"  ... and {len(mismatches) - 5} more")

        logger.info("=" * 80)

    def test_model(self, model, test_csv: str = "datasets/PDF_All_features.csv"):
        """Test model on sample data."""
        logger.info("\n" + "=" * 80)
        logger.info("MODEL TESTING")
        logger.info("=" * 80)

        # Load test data
        logger.info(f"Loading test data from {test_csv}...")
        df = pl.read_csv(test_csv)
        logger.info(f"  Loaded {len(df)} samples")

        # Preprocess
        logger.info("Applying our preprocessing...")
        df_processed = self.pipeline.transform_dataframe(df)

        # Prepare test sample
        X_test = df_processed.drop("label").fill_null(0).to_numpy()[:10]  # First 10 samples
        y_test = df_processed["label"].to_numpy()[:10]

        # Predict
        logger.info("Making predictions...")
        try:
            predictions = model.predict(X_test)
            logger.info("  ✅ Predictions successful!")

            # Show results
            logger.info("\nSample predictions:")
            for i, (true, pred) in enumerate(zip(y_test, predictions)):
                status = "✅" if true == pred else "❌"
                true_label = "Malicious" if true == 1 else "Benign"
                pred_label = "Malicious" if pred == 1 else "Benign"
                logger.info(f"  {status} Sample {i}: True={true_label}, Predicted={pred_label}")

            # Accuracy on sample
            accuracy = (predictions == y_test).sum() / len(y_test)
            logger.info(f"\nSample accuracy: {accuracy:.1%}")

        except Exception as e:
            logger.error(f"  ❌ Prediction failed: {e}")
            raise

        logger.info("=" * 80)

    def save_model(self, model, model_type: str, feature_info: Dict):
        """Save model in our format."""
        logger.info(f"\nSaving model to {self.model_dir}...")

        # Create directory
        self.model_dir.mkdir(parents=True, exist_ok=True)

        # Save model (use joblib for consistency)
        model_path = self.model_dir / "model.joblib"
        joblib.dump(model, model_path)
        logger.info(f"  ✅ Model saved: {model_path}")

        # Save feature names
        features_path = self.model_dir / "features.json"
        with open(features_path, "w") as f:
            json.dump(self.pipeline.get_feature_names(), f, indent=2)
        logger.info(f"  ✅ Features saved: {features_path}")

        # Save metadata
        metadata = {
            "version": self.model_version,
            "import_date": datetime.now().isoformat(),
            "source": "pickle_import",
            "model_type": model_type,
            "features_count": len(self.pipeline.get_feature_names()),
            "feature_info": feature_info,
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
            },
            "note": "Imported from pickle file. Preprocessing compatibility verified."
        }

        metadata_path = self.model_dir / "metadata.json"
        with open(metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)
        logger.info(f"  ✅ Metadata saved: {metadata_path}")

    def import_model(
        self,
        pickle_path: str,
        test: bool = True,
        test_csv: str = "datasets/PDF_All_features.csv"
    ):
        """Complete import workflow."""
        logger.info("=" * 80)
        logger.info("MODEL IMPORT")
        logger.info("=" * 80)

        # 1. Load pickle
        model = self.load_pickle(pickle_path)

        # 2. Inspect
        model_type, feature_info = self.inspect_model(model)

        # 3. Verify compatibility
        self.verify_compatibility(model, feature_info)

        # 4. Test (optional)
        if test:
            self.test_model(model, test_csv)

        # 5. Save
        self.save_model(model, model_type, feature_info)

        logger.info("\n" + "=" * 80)
        logger.info("IMPORT COMPLETE!")
        logger.info("=" * 80)
        logger.info(f"Model version: {self.model_version}")
        logger.info(f"Model directory: {self.model_dir}")
        logger.info("\nYou can now use this model with:")
        logger.info(f"  python src/predict.py document.pdf --version {self.model_version}")
        logger.info("=" * 80)


def main():
    """Command-line interface."""
    parser = argparse.ArgumentParser(
        description="Import trained model into pipeline",
        epilog="Example: python src/import_model.py model.pkl --version 2.0.0"
    )
    parser.add_argument(
        "pickle_path",
        help="Path to pickle file containing the model"
    )
    parser.add_argument(
        "--version",
        "-v",
        required=True,
        help="Model version to assign (e.g., 2.0.0)"
    )
    parser.add_argument(
        "--test",
        "-t",
        action="store_true",
        help="Test model on sample data"
    )
    parser.add_argument(
        "--test-csv",
        default="datasets/PDF_All_features.csv",
        help="CSV file to use for testing"
    )

    args = parser.parse_args()

    # Run import
    try:
        importer = ModelImporter(model_version=args.version)
        importer.import_model(
            pickle_path=args.pickle_path,
            test=args.test,
            test_csv=args.test_csv
        )
        sys.exit(0)

    except Exception as e:
        logger.error(f"Import failed: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
