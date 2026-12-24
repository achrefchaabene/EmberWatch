"""Unit tests for experimental M4 shadow inference."""

import hashlib
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from PIL import Image

from src.false_alarms.data_science import m4_shadow


def digest(path):
    """Calculer SHA256 pour les fixtures."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_model(
    tmp_path,
    monkeypatch,
    intercept=0.0,
    scale=None,
    classes=None
):
    """Construire un modele synthetique pour les tests."""

    path = tmp_path / "synthetic_model.npz"

    np.savez_compressed(
        path,
        mean=np.zeros(256),
        scale=(
            np.ones(256) if scale is None else scale
        ),
        coef=np.zeros((1, 256)),
        intercept=np.array([intercept]),
        classes=(
            np.array([0, 1])
            if classes is None else classes
        )
    )

    # Autoriser uniquement le hash de cette fixture synthetique.
    monkeypatch.setattr(
        m4_shadow, "MODEL_SHA256", digest(path)
    )

    return path


@pytest.fixture
def roi(tmp_path):
    """Creer une image locale synthetique."""

    path = tmp_path / "roi.png"

    Image.new("RGB", (64, 64), (120, 130, 140)).save(path)

    return path


@pytest.mark.parametrize(
    "intercept, expected_keep",
    [
        (-4.0, False),
        (0.0, True),
        (4.0, True)
    ]
)
def test_shadow_threshold_and_preserve_m2(
    tmp_path,
    monkeypatch,
    roi,
    intercept,
    expected_keep
):
    """Verifier les decisions sous, sur et au-dessus du seuil."""

    model = make_model(
        tmp_path, monkeypatch, intercept=intercept
    )

    scorer = m4_shadow.M4ShadowScorer(model)

    result = scorer.score(roi, digest(roi))

    expected = 1 / (1 + np.exp(-intercept))

    assert result.probability_smoke == pytest.approx(expected)
    assert result.hypothetical_keep is expected_keep

    # Aucune decision Shadow ne supprime les alertes M2.
    assert result.operational_action == "PRESERVE_M2"
    assert result.experimental_only is True
    assert result.threshold == 0.50


def test_reject_corrupted_model(tmp_path, monkeypatch):
    """Refuser un modele modifie apres son gel."""

    model = make_model(tmp_path, monkeypatch)

    with model.open("ab") as f:
        f.write(b"corruption")

    with pytest.raises(ValueError, match="model integrity"):
        m4_shadow.M4ShadowScorer(model)


def test_reject_invalid_feature_hash(tmp_path, monkeypatch):
    """Refuser un feature extractor non conforme."""

    model = make_model(tmp_path, monkeypatch)

    monkeypatch.setattr(
        m4_shadow, "FEATURE_SHA256", "0" * 64
    )

    with pytest.raises(ValueError, match="feature extractor"):
        m4_shadow.M4ShadowScorer(model)


def test_reject_corrupted_roi(tmp_path, monkeypatch, roi):
    """Refuser une ROI modifiee apres calcul du hash."""

    model = make_model(tmp_path, monkeypatch)

    scorer = m4_shadow.M4ShadowScorer(model)

    original_sha = digest(roi)

    Image.new("RGB", (64, 64), (0, 0, 0)).save(roi)

    with pytest.raises(ValueError, match="ROI integrity"):
        scorer.score(roi, original_sha)


def test_reject_invalid_scale(tmp_path, monkeypatch):
    """Refuser une normalisation avec division par zero."""

    scale = np.ones(256)
    scale[0] = 0

    model = make_model(
        tmp_path, monkeypatch, scale=scale
    )

    with pytest.raises(ValueError, match="normalization"):
        m4_shadow.M4ShadowScorer(model)


def test_reject_invalid_classes(tmp_path, monkeypatch):
    """Refuser un encodage de classes incompatible."""

    model = make_model(
        tmp_path,
        monkeypatch,
        classes=np.array([1, 0])
    )

    with pytest.raises(ValueError, match="model classes"):
        m4_shadow.M4ShadowScorer(model)


def test_shadow_result_immutable(tmp_path, monkeypatch, roi):
    """Proteger le resultat contre les modifications accidentelles."""

    model = make_model(tmp_path, monkeypatch)

    scorer = m4_shadow.M4ShadowScorer(model)

    result = scorer.score(roi, digest(roi))

    with pytest.raises(FrozenInstanceError):
        result.operational_action = "REJECT"
