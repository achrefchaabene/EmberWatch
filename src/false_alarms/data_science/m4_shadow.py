"""Experimental M4 shadow inference.

This module must never suppress operational M2 detections.
It is not connected to the operational API.
"""

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np


# Configuration experimentale gelee
MODEL_VERSION = "M4_EXPERIMENTAL_LOGISTIC_BASELINE_V1"
THRESHOLD = 0.50

MODEL_SHA256 = (
    "4e64cb04f45eb962ae2cb9fb8fa1b05d"
    "35ad1e2fde7dcc3b29b6b87e0d3096d2"
)

FEATURE_SHA256 = (
    "c4760ad231f91595c789b4f15c1c2dca"
    "ca368cf95a2dbdbbd100e5546085ca9b"
)


def sha256(path):
    """Calculer l empreinte d un fichier."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class M4ShadowResult:
    """Resultat experimental sans decision operationnelle."""

    probability_smoke: float
    hypothetical_keep: bool
    roi_sha256: str
    threshold: float = THRESHOLD
    model_version: str = MODEL_VERSION
    model_sha256: str = MODEL_SHA256
    feature_extractor_sha256: str = FEATURE_SHA256
    experimental_only: bool = True
    operational_action: str = "PRESERVE_M2"


class M4ShadowScorer:
    """Charger explicitement le modele experimental gele."""

    def __init__(self, model_path):

        self.model_path = Path(model_path)

        # Charger uniquement le modele dont le hash est valide.
        model_bytes = self.model_path.read_bytes()

        if hashlib.sha256(model_bytes).hexdigest() != MODEL_SHA256:
            raise ValueError("M4 model integrity verification failed")

        # Verifier le feature extractor integre.
        feature_path = Path(__file__).with_name(
            "m4_shadow_features.py"
        )

        if sha256(feature_path) != FEATURE_SHA256:
            raise ValueError("M4 feature extractor integrity failed")

        # Importer exactement le pipeline original.
        from .m4_shadow_features import extract_features

        self._extract_features = extract_features

        # Charger les parametres sans autoriser pickle.
        with np.load(
            io.BytesIO(model_bytes), allow_pickle=False
        ) as model:

            self._mean = model["mean"].copy()
            self._scale = model["scale"].copy()
            self._coef = model["coef"].copy()
            self._intercept = model["intercept"].copy()
            classes = model["classes"].copy()

        # Valider les dimensions du modele.
        if self._mean.shape != (256,):
            raise ValueError("Invalid mean dimensions")

        if self._scale.shape != (256,):
            raise ValueError("Invalid scale dimensions")

        if self._coef.shape != (1, 256):
            raise ValueError("Invalid coefficient dimensions")

        if self._intercept.shape != (1,):
            raise ValueError("Invalid intercept dimensions")

        if classes.tolist() != [0, 1]:
            raise ValueError("Invalid model classes")

        # Interdire les parametres invalides ou non finis.
        for array in (
            self._mean, self._scale,
            self._coef, self._intercept
        ):
            if not np.isfinite(array).all():
                raise ValueError("Non-finite model parameters")

            # Proteger les parametres contre les modifications.
            array.setflags(write=False)

        if not np.all(self._scale > 0):
            raise ValueError("Invalid normalization scale")

    def score(self, roi_path, expected_roi_sha256):
        """Evaluer une ROI sans modifier les predictions M2."""

        roi_path = Path(roi_path)

        # Verifier la provenance de la ROI.
        if sha256(roi_path) != expected_roi_sha256:
            raise ValueError("ROI integrity verification failed")

        # Extraire les features avec le pipeline original.
        features = self._extract_features(roi_path)

        if features.shape != (256,):
            raise ValueError("Invalid feature dimensions")

        if not np.isfinite(features).all():
            raise ValueError("Non-finite ROI features")

        # Reutiliser exclusivement la normalisation TRAIN.
        standardized = (
            features - self._mean
        ) / self._scale

        if not np.isfinite(standardized).all():
            raise ValueError("Invalid standardized features")

        # Calculer le logit avec les poids geles.
        logit = float(
            standardized @ self._coef[0]
            + self._intercept[0]
        )

        if not np.isfinite(logit):
            raise ValueError("Invalid M4 logit")

        # Appliquer la fonction sigmoid originale.
        probability = float(
            1.0 / (
                1.0 + np.exp(-np.clip(logit, -700, 700))
            )
        )

        # Verifier que la ROI reste inchangee.
        if sha256(roi_path) != expected_roi_sha256:
            raise ValueError("ROI modified during inference")

        # Retourner uniquement un resultat hypothetique.
        # Aucune detection M2 ne doit etre supprimee.
        return M4ShadowResult(
            probability_smoke=probability,
            hypothetical_keep=probability >= THRESHOLD,
            roi_sha256=expected_roi_sha256
        )
