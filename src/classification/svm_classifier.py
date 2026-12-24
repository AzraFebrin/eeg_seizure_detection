"""Reusable SVM inference for EEG-derived CNN features."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def calculate_sha256(path):
    """Calculate the SHA-256 fingerprint of a file."""

    digest = hashlib.sha256()

    with Path(path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def read_json(path):
    """Load a JSON configuration file."""

    with Path(path).open(
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


class EEGSVMClassifier:
    """Load and execute a persisted EEG feature classifier."""

    def __init__(
        self,
        project_dir,
        configuration_id,
        verify_integrity=True
    ):

        self.project_dir = Path(
            project_dir
        ).expanduser().resolve()

        self.configuration_id = str(
            configuration_id
        )

        registry_path = (
            self.project_dir
            / "results"
            / "metrics"
            / "svm"
            / "svm_final_model_registry.csv"
        )

        completion_path = (
            self.project_dir
            / "configs"
            / "svm_reproducibility_completion.json"
        )

        if not registry_path.is_file():

            raise FileNotFoundError(registry_path)

        completion = read_json(completion_path)

        if not completion.get(
            "final_model_reproducibility_complete"
        ):

            raise ValueError(
                "SVM reproducibility verification incomplete."
            )

        if verify_integrity:

            if calculate_sha256(registry_path) != completion[
                "final_model_registry_sha256"
            ]:

                raise ValueError(
                    "Model registry fingerprint mismatch."
                )

        registry = pd.read_csv(
            registry_path,
            keep_default_na=False
        )

        matching_rows = registry.loc[
            registry["Configuration ID"]
            == self.configuration_id
        ]

        if len(matching_rows) != 1:

            raise ValueError(
                f"Unknown or duplicated configuration: "
                f"{self.configuration_id}"
            )

        row = matching_rows.iloc[0]

        self.feature_dimensions = int(
            row["Feature dimensions"]
        )

        self.model_path = self._resolve_path(
            row["Model relative path"]
        )

        self.metadata_path = self._resolve_path(
            row["Metadata relative path"]
        )

        self.threshold_path = self._resolve_path(
            row["Threshold relative path"]
        )

        self.metadata = read_json(
            self.metadata_path
        )

        self.threshold_record = read_json(
            self.threshold_path
        )

        if verify_integrity:

            if calculate_sha256(self.model_path) != row[
                "Model SHA-256"
            ]:

                raise ValueError(
                    "Model fingerprint mismatch."
                )

            if calculate_sha256(self.threshold_path) != row[
                "Threshold SHA-256"
            ]:

                raise ValueError(
                    "Threshold fingerprint mismatch."
                )

        for record in [
            self.metadata,
            self.threshold_record
        ]:

            if record["configuration_id"] != self.configuration_id:

                raise ValueError(
                    "Configuration identifier mismatch."
                )

            if record["model_sha256"] != row["Model SHA-256"]:

                raise ValueError(
                    "Model metadata fingerprint mismatch."
                )

            if record["search_fingerprint"] != completion[
                "search_fingerprint"
            ]:

                raise ValueError(
                    "Search fingerprint mismatch."
                )

        if self.metadata["selected_candidate"] != (
            self.threshold_record["selected_candidate"]
        ):

            raise ValueError(
                "Selected candidate mismatch."
            )

        if not self.threshold_record.get(
            "threshold_optimization_complete"
        ):

            raise ValueError(
                "Threshold optimization incomplete."
            )

        if self.threshold_record["prediction_rule"] != (
            "decision_score > threshold"
        ):

            raise ValueError(
                "Unsupported prediction rule."
            )

        if self.threshold_record["positive_class"] != 1:

            raise ValueError(
                "Unexpected positive class."
            )

        self.default_threshold = float(
            self.threshold_record["default_threshold"]
        )

        self.optimized_threshold = float(
            self.threshold_record["optimized_threshold"]
        )

        if not np.isfinite([
            self.default_threshold,
            self.optimized_threshold
        ]).all():

            raise ValueError(
                "Non-finite decision threshold."
            )

        # Load only trusted, locally generated model artifacts.

        self.pipeline = joblib.load(
            self.model_path
        )

        if not isinstance(
            self.pipeline,
            Pipeline
        ):

            raise TypeError(
                "Expected a fitted sklearn Pipeline."
            )

        scaler = self.pipeline.named_steps.get(
            "scaler"
        )

        classifier = self.pipeline.named_steps.get(
            "svm"
        )

        if not isinstance(
            scaler,
            StandardScaler
        ):

            raise TypeError(
                "Expected a fitted StandardScaler."
            )

        if not isinstance(
            classifier,
            SVC
        ):

            raise TypeError(
                "Expected a fitted SVC classifier."
            )

        if classifier.fit_status_ != 0:

            raise ValueError(
                "SVM solver did not converge."
            )

        if not np.array_equal(
            classifier.classes_,
            np.array([0, 1])
        ):

            raise ValueError(
                "Unexpected classifier classes."
            )

        if (
            scaler.n_features_in_
            != self.feature_dimensions
            or classifier.n_features_in_
            != self.feature_dimensions
        ):

            raise ValueError(
                "Model feature dimension mismatch."
            )


    def _resolve_path(self, relative_path):

        path = (
            self.project_dir / relative_path
        ).resolve()

        if not path.is_relative_to(
            self.project_dir
        ):

            raise ValueError(
                "Artifact path is outside the project."
            )

        if not path.is_file():

            raise FileNotFoundError(path)

        return path


    def validate_features(self, features):
        """Validate and convert CNN feature vectors."""

        features = np.asarray(
            features,
            dtype=np.float64
        )

        if features.ndim == 1:

            features = features.reshape(1, -1)

        if features.ndim != 2:

            raise ValueError(
                "Features must be a one- or two-dimensional array."
            )

        if features.shape[0] == 0:

            raise ValueError(
                "At least one observation is required."
            )

        if features.shape[1] != self.feature_dimensions:

            raise ValueError(
                f"Expected {self.feature_dimensions} features, "
                f"received {features.shape[1]}."
            )

        if not np.isfinite(features).all():

            raise ValueError(
                "Features contain NaN or infinite values."
            )

        return np.ascontiguousarray(
            features,
            dtype=np.float64
        )


    def decision_function(self, features):
        """Return raw SVM decision scores."""

        features = self.validate_features(
            features
        )

        scores = np.asarray(
            self.pipeline.decision_function(features),
            dtype=np.float64
        )

        if scores.shape != (len(features),):

            raise ValueError(
                "Unexpected decision score shape."
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Non-finite decision scores."
            )

        return scores


    def get_threshold(self, operating_point="optimized"):
        """Return a persisted decision threshold."""

        if operating_point == "optimized":

            return self.optimized_threshold

        if operating_point == "default":

            return self.default_threshold

        raise ValueError(
            "Operating point must be default or optimized."
        )


    def predict_from_scores(
        self,
        scores,
        operating_point="optimized"
    ):
        """Apply a persisted threshold to decision scores."""

        scores = np.asarray(
            scores,
            dtype=np.float64
        )

        if scores.ndim != 1 or scores.size == 0:

            raise ValueError(
                "Expected a non-empty one-dimensional score array."
            )

        if not np.isfinite(scores).all():

            raise ValueError(
                "Decision scores must be finite."
            )

        threshold = self.get_threshold(
            operating_point
        )

        return (
            scores > threshold
        ).astype(np.int64)


    def predict(
        self,
        features,
        operating_point="optimized"
    ):
        """Return binary classification predictions."""

        scores = self.decision_function(
            features
        )

        return self.predict_from_scores(
            scores,
            operating_point
        )


    def predict_with_scores(
        self,
        features,
        operating_point="optimized"
    ):
        """Return predictions, raw scores and applied threshold."""

        scores = self.decision_function(
            features
        )

        predictions = self.predict_from_scores(
            scores,
            operating_point
        )

        return {
            "configuration_id": self.configuration_id,
            "operating_point": operating_point,
            "threshold": self.get_threshold(operating_point),
            "decision_scores": scores,
            "predictions": predictions
        }
