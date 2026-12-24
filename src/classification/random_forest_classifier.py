"""Reusable Random Forest classifier for EEG-derived CNN features."""

import hashlib
import json

from pathlib import Path

import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier


def calculate_sha256(file_path):

    digest = hashlib.sha256()

    with Path(file_path).open("rb") as file:

        for chunk in iter(
            lambda: file.read(8 * 1024 * 1024),
            b""
        ):

            digest.update(chunk)

    return digest.hexdigest()


def load_random_forest_classifier(
    project_dir,
    configuration_id,
    verify_integrity=True
):

    project_dir = Path(project_dir)

    registry_path = (
        project_dir
        / "results"
        / "metrics"
        / "random_forest"
        / "threshold_optimization"
        / "rf_optimized_threshold_registry.json"
    )

    completion_path = (
        project_dir
        / "configs"
        / "rf_threshold_completion.json"
    )

    with completion_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        completion = json.load(file)

    if not completion["threshold_optimization_complete"]:

        raise RuntimeError(
            "Threshold optimization incomplete."
        )

    if verify_integrity:

        if calculate_sha256(registry_path) != (
            completion["threshold_registry_sha256"]
        ):

            raise ValueError(
                "Threshold registry fingerprint mismatch."
            )

    with registry_path.open(
        "r",
        encoding="utf-8"
    ) as file:

        registry = json.load(file)

    if registry["search_fingerprint"] != (
        completion["search_fingerprint"]
    ):

        raise ValueError(
            "Search fingerprint mismatch."
        )

    if configuration_id not in registry["configurations"]:

        raise ValueError(
            f"Unknown configuration: {configuration_id}"
        )

    entry = registry["configurations"][
        configuration_id
    ]

    architecture, representation, variant = (
        configuration_id.split("_")
    )

    model_path = (
        project_dir
        / "models"
        / "random_forest"
        / architecture
        / representation
        / variant
        / "rf_model.joblib"
    )

    if verify_integrity:

        if calculate_sha256(model_path) != (
            entry["model_sha256"]
        ):

            raise ValueError(
                "Random Forest model fingerprint mismatch."
            )

    # Only load trusted model files from this project.
    model = joblib.load(model_path)

    if not isinstance(
        model,
        RandomForestClassifier
    ):

        raise TypeError(
            "Invalid Random Forest model."
        )

    if not np.array_equal(
        model.classes_,
        np.array([0, 1])
    ):

        raise ValueError(
            "Unexpected classifier labels."
        )

    if model.n_jobs != 1:

        raise ValueError(
            "Unexpected probability scoring configuration."
        )

    threshold = float(
        entry["optimized_threshold"]
    )

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Invalid optimized threshold."
        )

    return model, threshold


def predict_random_forest(
    model,
    X_features,
    threshold=0.5
):

    X_features = np.ascontiguousarray(
        X_features,
        dtype=np.float32
    )

    if X_features.ndim != 2:

        raise ValueError(
            "Expected a two-dimensional feature matrix."
        )

    if X_features.shape[1] != model.n_features_in_:

        raise ValueError(
            "Unexpected input feature dimensions."
        )

    if not np.isfinite(X_features).all():

        raise ValueError(
            "Non-finite feature values."
        )

    threshold = float(threshold)

    if not 0.0 <= threshold <= 1.0:

        raise ValueError(
            "Threshold must be between zero and one."
        )

    probabilities = model.predict_proba(
        X_features
    )

    positive_index = int(
        np.flatnonzero(
            model.classes_ == 1
        )[0]
    )

    scores = np.clip(
        probabilities[:, positive_index],
        0.0,
        1.0
    )

    if not np.isfinite(scores).all():

        raise ValueError(
            "Non-finite probability scores."
        )

    predictions = (
        scores > threshold
    ).astype(np.int64)

    return {
        "scores": scores,
        "predictions": predictions,
        "threshold": threshold
    }
