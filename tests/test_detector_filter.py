"""Class filter of SmokeDetector (no weights, no GPU: only the rule)."""

from src.detection.detector import is_smoke


def test_single_class_model_keeps_every_box_whatever_its_name():
    # Regression: single_cls=True renames the only class to "item"; filtering on the
    # name "smoke" dropped EVERY detection of the trained model.
    assert is_smoke("item", n_classes=1)
    assert is_smoke("smoke", n_classes=1)


def test_multi_class_model_keeps_only_smoke():
    assert is_smoke("Smoke", n_classes=2)
    assert not is_smoke("fire", n_classes=2)
