
"""Tests unitaires du contrat d'annotation humaine M4."""

from __future__ import annotations

import unittest

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timezone

from src.false_alarms.contract import (
    DatasetSplit,
    HardNegativeCandidate,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

from src.false_alarms.annotation_contract import (
    ANNOTATION_VERSION,
    HumanAnnotation,
    validate_text,
    validate_sha256,
    validate_candidate_id,
    validate_annotation_id,
    validate_utc_timestamp,
    validate_annotation_decision,
    validate_candidate_for_annotation,
    validate_annotation_binding,
    create_human_annotation,
    apply_human_annotation,
    is_eligible_for_training,
    is_eligible_for_validation,
)


class TestAnnotationContract(unittest.TestCase):
    """Vérifier les règles métier du workflow d'annotation."""

    # =====================================================
    # 1. Préparation des données de test
    # =====================================================

    def setUp(self):
        """Préparer des candidats fictifs pour chaque test."""

        self.train_candidate = HardNegativeCandidate(
            sequence_id="20160604_FIRE_rm-n-mobo-c",
            image_path=(
                "20160604_FIRE_rm-n-mobo-c/"
                "1465063200_-02400.jpg"
            ),
            relative_seconds=-2400,
            split=DatasetSplit.TRAIN,
            box=(10.0, 20.0, 100.0, 150.0),
            confidence=0.85,
            model_version="yolo-smoke@annotation-test",
        )

        self.val_candidate = HardNegativeCandidate(
            sequence_id="20230101_FIRE_rm-n-mobo-c",
            image_path=(
                "20230101_FIRE_rm-n-mobo-c/"
                "1672531200_+00060.jpg"
            ),
            relative_seconds=60,
            split=DatasetSplit.VAL,
            box=(50.0, 60.0, 150.0, 200.0),
            confidence=0.90,
            model_version="yolo-smoke@annotation-test",
        )

        self.test_candidate = HardNegativeCandidate(
            sequence_id="20250101_FIRE_rm-n-mobo-c",
            image_path=(
                "20250101_FIRE_rm-n-mobo-c/"
                "1735689600_+00060.jpg"
            ),
            relative_seconds=60,
            split=DatasetSplit.TEST,
            box=(50.0, 60.0, 150.0, 200.0),
            confidence=0.90,
            model_version="yolo-smoke@annotation-test",
        )

        # Empreintes fictives utilisées uniquement dans les tests.
        self.image_hash = "a" * 64
        self.report_hash = "b" * 64

    def make_annotation(self, candidate=None, **overrides):
        """Créer une annotation de test avec des valeurs par défaut."""

        if candidate is None:
            candidate = self.train_candidate

        parameters = {
            "candidate": candidate,
            "annotator_id": "test_annotator",
            "category": NegativeCategory.CLOUD,
            "review_status": ReviewStatus.VERIFIED,
            "notes": "Nuage identifié lors de la revue.",
            "prediction_source": "m2",
            "image_sha256": self.image_hash,
            "mining_report_sha256": self.report_hash,
        }

        # Permettre la modification ciblée des paramètres.
        parameters.update(overrides)

        return create_human_annotation(**parameters)

    # =====================================================
    # 2. Validation des champs textuels
    # =====================================================

    def test_valid_text(self):
        """Accepter une chaîne non vide et correctement formatée."""

        validate_text("annotator_01", "annotator_id")

    def test_invalid_text_type(self):
        """Refuser les valeurs non textuelles."""

        for value in (None, 123, True, [], {}):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_text(value, "annotator_id")

    def test_empty_text(self):
        """Refuser les chaînes vides."""

        for value in ("", " ", "\t", "\n"):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_text(value, "notes")

    def test_text_surrounding_spaces(self):
        """Refuser les espaces autour des champs obligatoires."""

        for value in (" user", "user ", " user "):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_text(value, "annotator_id")

    # =====================================================
    # 3. Validation des empreintes et identifiants
    # =====================================================

    def test_valid_sha256(self):
        """Accepter une empreinte SHA-256 valide."""

        validate_sha256(self.image_hash, "image_sha256")

    def test_invalid_sha256(self):
        """Refuser les empreintes mal formées."""

        invalid_values = (
            "",
            "a" * 63,
            "a" * 65,
            "g" * 64,
            "A" * 64,
            None,
            123,
        )

        for value in invalid_values:

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_sha256(value, "image_sha256")

    def test_valid_candidate_id(self):
        """Accepter un identifiant produit par le mining."""

        candidate_id = generate_candidate_id(
            self.train_candidate
        )

        validate_candidate_id(candidate_id)

    def test_invalid_candidate_id(self):
        """Refuser les identifiants de candidats invalides."""

        invalid_values = (
            "",
            "m4_123",
            "m4_" + "g" * 64,
            "m4_" + "a" * 63,
            "other_" + "a" * 64,
            None,
        )

        for value in invalid_values:

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_candidate_id(value)

    def test_valid_annotation_id(self):
        """Accepter un identifiant d'annotation valide."""

        validate_annotation_id("ann_" + "a" * 32)

    def test_invalid_annotation_id(self):
        """Refuser les identifiants d'annotations invalides."""

        invalid_values = (
            "",
            "ann_123",
            "ann_" + "a" * 31,
            "ann_" + "g" * 32,
            "other_" + "a" * 32,
            None,
        )

        for value in invalid_values:

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_annotation_id(value)

    # =====================================================
    # 4. Validation des horodatages UTC
    # =====================================================

    def test_valid_utc_timestamp(self):
        """Accepter un horodatage ISO 8601 en UTC."""

        timestamp = validate_utc_timestamp(
            "2026-12-15T12:00:00+00:00"
        )

        self.assertEqual(
            timestamp.utcoffset(),
            timezone.utc.utcoffset(None),
        )

    def test_utc_timestamp_with_z(self):
        """Accepter la notation UTC avec le suffixe Z."""

        timestamp = validate_utc_timestamp(
            "2026-12-15T12:00:00Z"
        )

        self.assertEqual(
            timestamp.utcoffset(),
            timezone.utc.utcoffset(None),
        )

    def test_timestamp_without_timezone(self):
        """Refuser un horodatage sans fuseau horaire."""

        with self.assertRaises(ValueError):
            validate_utc_timestamp(
                "2026-12-15T12:00:00"
            )

    def test_non_utc_timestamp(self):
        """Refuser un décalage horaire différent de zéro."""

        with self.assertRaises(ValueError):
            validate_utc_timestamp(
                "2026-12-15T12:00:00+01:00"
            )

    def test_invalid_timestamp(self):
        """Refuser les dates invalides."""

        for value in ("invalid", "", "2026-13-45", None):

            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    validate_utc_timestamp(value)

    # =====================================================
    # 5. Validation des décisions humaines
    # =====================================================

    def test_verified_known_categories(self):
        """Accepter toutes les catégories visuelles connues."""

        for category in NegativeCategory:

            if category == NegativeCategory.UNKNOWN:
                continue

            with self.subTest(category=category):
                validate_annotation_decision(
                    category,
                    ReviewStatus.VERIFIED,
                )

    def test_verified_unknown_rejected(self):
        """Refuser une annotation vérifiée mais inconnue."""

        with self.assertRaises(ValueError):
            validate_annotation_decision(
                NegativeCategory.UNKNOWN,
                ReviewStatus.VERIFIED,
            )

    def test_ambiguous_unknown_accepted(self):
        """Accepter une décision ambiguë sans classe imposée."""

        validate_annotation_decision(
            NegativeCategory.UNKNOWN,
            ReviewStatus.AMBIGUOUS,
        )

    def test_ambiguous_known_category_rejected(self):
        """Refuser une catégorie connue pour un cas ambigu."""

        for category in NegativeCategory:

            if category == NegativeCategory.UNKNOWN:
                continue

            with self.subTest(category=category):
                with self.assertRaises(ValueError):
                    validate_annotation_decision(
                        category,
                        ReviewStatus.AMBIGUOUS,
                    )

    def test_pending_decision_rejected(self):
        """Réserver PENDING aux candidats non examinés."""

        with self.assertRaises(ValueError):
            validate_annotation_decision(
                NegativeCategory.UNKNOWN,
                ReviewStatus.PENDING,
            )

    def test_invalid_category_type(self):
        """Refuser une chaîne à la place de l'énumération."""

        with self.assertRaises(ValueError):
            validate_annotation_decision(
                "cloud",
                ReviewStatus.VERIFIED,
            )

    def test_invalid_review_status_type(self):
        """Refuser un statut non conforme au contrat."""

        with self.assertRaises(ValueError):
            validate_annotation_decision(
                NegativeCategory.CLOUD,
                "verified",
            )

    # =====================================================
    # 6. Création et propriétés des annotations
    # =====================================================

    def test_create_verified_annotation(self):
        """Créer une annotation humaine vérifiée."""

        annotation = self.make_annotation()

        self.assertIsInstance(
            annotation,
            HumanAnnotation,
        )

        self.assertEqual(
            annotation.category,
            NegativeCategory.CLOUD,
        )

        self.assertEqual(
            annotation.review_status,
            ReviewStatus.VERIFIED,
        )

        self.assertTrue(annotation.is_verified)
        self.assertTrue(annotation.is_hard_negative)
        self.assertTrue(annotation.is_real_prediction)

        self.assertEqual(
            annotation.annotation_version,
            ANNOTATION_VERSION,
        )

        self.assertIsNone(
            annotation.previous_annotation_id
        )

    def test_annotation_candidate_identity(self):
        """Conserver l'identifiant stable du candidat."""

        annotation = self.make_annotation()

        self.assertEqual(
            annotation.candidate_id,
            generate_candidate_id(self.train_candidate),
        )

    def test_annotation_unique_ids(self):
        """Créer un identifiant distinct pour chaque décision."""

        first = self.make_annotation()
        second = self.make_annotation()

        self.assertNotEqual(
            first.annotation_id,
            second.annotation_id,
        )

    def test_annotation_timestamp(self):
        """Générer un horodatage UTC lors de la création."""

        before = datetime.now(timezone.utc)

        annotation = self.make_annotation()

        after = datetime.now(timezone.utc)

        timestamp = validate_utc_timestamp(
            annotation.annotated_at_utc
        )

        self.assertGreaterEqual(timestamp, before)
        self.assertLessEqual(timestamp, after)

    def test_annotation_provenance(self):
        """Conserver les informations de traçabilité."""

        annotation = self.make_annotation()

        self.assertEqual(
            annotation.annotator_id,
            "test_annotator",
        )

        self.assertEqual(
            annotation.image_sha256,
            self.image_hash,
        )

        self.assertEqual(
            annotation.mining_report_sha256,
            self.report_hash,
        )

    def test_annotation_immutable(self):
        """Interdire la modification directe d'une annotation."""

        annotation = self.make_annotation()

        with self.assertRaises(FrozenInstanceError):
            annotation.notes = "Modification interdite"

    def test_smoke_not_hard_negative(self):
        """Ne pas considérer la fumée comme un hard negative."""

        annotation = self.make_annotation(
            category=NegativeCategory.SMOKE
        )

        self.assertTrue(annotation.is_verified)
        self.assertFalse(annotation.is_hard_negative)

    def test_all_negative_categories(self):
        """Identifier les catégories négatives vérifiées."""

        for category in NegativeCategory:

            if category in {
                NegativeCategory.SMOKE,
                NegativeCategory.UNKNOWN,
            }:
                continue

            with self.subTest(category=category):

                annotation = self.make_annotation(
                    category=category
                )

                self.assertTrue(
                    annotation.is_hard_negative
                )

    def test_ambiguous_annotation(self):
        """Conserver les cas incertains sans les vérifier."""

        annotation = self.make_annotation(
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
            notes="Nature de la detection incertaine.",
        )

        self.assertFalse(annotation.is_verified)
        self.assertFalse(annotation.is_hard_negative)

    def test_synthetic_annotation(self):
        """Identifier explicitement une prédiction synthétique."""

        annotation = self.make_annotation(
            prediction_source="synthetic"
        )

        self.assertFalse(annotation.is_real_prediction)

    # =====================================================
    # 7. Rejet des annotations invalides
    # =====================================================

    def test_missing_annotator(self):
        """Exiger l'identité déclarée de l'annotateur."""

        with self.assertRaises(ValueError):
            self.make_annotation(annotator_id="")

    def test_missing_notes(self):
        """Exiger une justification de la décision."""

        with self.assertRaises(ValueError):
            self.make_annotation(notes="")

    def test_invalid_prediction_source(self):
        """Refuser les sources de prédictions non autorisées."""

        for source in ("unknown", "manual", "", None, []):

            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    self.make_annotation(
                        prediction_source=source
                    )

    def test_invalid_image_hash(self):
        """Refuser une empreinte d'image incorrecte."""

        with self.assertRaises(ValueError):
            self.make_annotation(
                image_sha256="invalid"
            )

    def test_invalid_report_hash(self):
        """Refuser une empreinte de rapport incorrecte."""

        with self.assertRaises(ValueError):
            self.make_annotation(
                mining_report_sha256="invalid"
            )

    def test_unsupported_annotation_version(self):
        """Refuser une version inconnue du contrat."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            replace(
                annotation,
                annotation_version="99.0",
            )

    def test_self_reference_rejected(self):
        """Interdire une annotation qui se référence elle-même."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            replace(
                annotation,
                previous_annotation_id=(
                    annotation.annotation_id
                ),
            )

    def test_invalid_previous_annotation_id(self):
        """Refuser une référence précédente mal formée."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            replace(
                annotation,
                previous_annotation_id="invalid",
            )

    # =====================================================
    # 8. Protection des candidats et des partitions
    # =====================================================

    def test_valid_train_candidate(self):
        """Autoriser un candidat brut du TRAIN."""

        validate_candidate_for_annotation(
            self.train_candidate
        )

    def test_valid_val_candidate(self):
        """Autoriser un candidat brut de validation."""

        validate_candidate_for_annotation(
            self.val_candidate
        )

    def test_test_candidate_rejected(self):
        """Interdire l'annotation des candidats TEST."""

        with self.assertRaises(ValueError):
            self.make_annotation(
                candidate=self.test_candidate
            )

    def test_temporal_split_mismatch(self):
        """Refuser une partition contraire à l'année."""

        candidate = replace(
            self.train_candidate,
            split=DatasetSplit.VAL,
        )

        with self.assertRaises(ValueError):
            validate_candidate_for_annotation(candidate)

    def test_invalid_candidate_type(self):
        """Refuser un objet qui n'est pas un candidat M4."""

        with self.assertRaises(ValueError):
            validate_candidate_for_annotation({})

    def test_already_verified_candidate_rejected(self):
        """Exiger le candidat brut pour toute nouvelle décision."""

        candidate = replace(
            self.train_candidate,
            category=NegativeCategory.CLOUD,
            review_status=ReviewStatus.VERIFIED,
            annotation_source="human:existing",
        )

        with self.assertRaises(ValueError):
            validate_candidate_for_annotation(candidate)

    def test_raw_known_category_rejected(self):
        """Refuser un candidat brut avec une classe connue."""

        candidate = replace(
            self.train_candidate,
            category=NegativeCategory.CLOUD,
        )

        with self.assertRaises(ValueError):
            validate_candidate_for_annotation(candidate)

    def test_raw_annotation_source_rejected(self):
        """Refuser une provenance humaine sur un candidat brut."""

        candidate = replace(
            self.train_candidate,
            annotation_source="human:existing",
        )

        with self.assertRaises(ValueError):
            validate_candidate_for_annotation(candidate)

    # =====================================================
    # 9. Révision et historique des décisions
    # =====================================================

    def make_previous_annotation(self, **overrides):
        """Préparer une ancienne décision sans attente réelle."""

        annotation = self.make_annotation()

        parameters = {
            "annotated_at_utc": (
                "2000-01-01T00:00:00+00:00"
            )
        }

        parameters.update(overrides)

        return replace(annotation, **parameters)

    def test_annotation_revision(self):
        """Créer une révision liée à la décision précédente."""

        previous = self.make_previous_annotation()

        revised = self.make_annotation(
            previous_annotation=previous,
            category=NegativeCategory.FOG,
            notes="Correction apres une seconde inspection.",
        )

        self.assertEqual(
            revised.previous_annotation_id,
            previous.annotation_id,
        )

        self.assertEqual(
            revised.candidate_id,
            previous.candidate_id,
        )

        self.assertNotEqual(
            revised.annotation_id,
            previous.annotation_id,
        )

        self.assertEqual(
            previous.category,
            NegativeCategory.CLOUD,
        )

        self.assertEqual(
            revised.category,
            NegativeCategory.FOG,
        )

    def test_revision_chronological_order(self):
        """Refuser une révision antérieure à son prédécesseur."""

        previous = self.make_previous_annotation(
            annotated_at_utc=(
                "9999-01-01T00:00:00+00:00"
            )
        )

        with self.assertRaises(ValueError):
            self.make_annotation(
                previous_annotation=previous
            )

    def test_revision_candidate_mismatch(self):
        """Interdire une révision concernant un autre candidat."""

        previous = self.make_previous_annotation()

        with self.assertRaises(ValueError):
            self.make_annotation(
                candidate=self.val_candidate,
                previous_annotation=previous,
            )

    def test_revision_prediction_source_mismatch(self):
        """Interdire un changement de provenance."""

        previous = self.make_previous_annotation()

        with self.assertRaises(ValueError):
            self.make_annotation(
                previous_annotation=previous,
                prediction_source="synthetic",
            )

    def test_revision_image_hash_mismatch(self):
        """Interdire une révision sur une autre image."""

        previous = self.make_previous_annotation()

        with self.assertRaises(ValueError):
            self.make_annotation(
                previous_annotation=previous,
                image_sha256="c" * 64,
            )

    def test_revision_report_hash_mismatch(self):
        """Interdire un changement du rapport de mining."""

        previous = self.make_previous_annotation()

        with self.assertRaises(ValueError):
            self.make_annotation(
                previous_annotation=previous,
                mining_report_sha256="d" * 64,
            )

    def test_invalid_previous_annotation_type(self):
        """Refuser un prédécesseur de type incorrect."""

        with self.assertRaises(ValueError):
            self.make_annotation(
                previous_annotation={}
            )

    # =====================================================
    # 10. Association et application des annotations
    # =====================================================

    def test_valid_annotation_binding(self):
        """Associer une décision au candidat correspondant."""

        annotation = self.make_annotation()

        validate_annotation_binding(
            self.train_candidate,
            annotation,
        )

    def test_annotation_binding_mismatch(self):
        """Refuser une annotation destinée à un autre candidat."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            validate_annotation_binding(
                self.val_candidate,
                annotation,
            )

    def test_invalid_annotation_binding_type(self):
        """Refuser une annotation de type incorrect."""

        with self.assertRaises(ValueError):
            validate_annotation_binding(
                self.train_candidate,
                {},
            )

    def test_apply_verified_annotation(self):
        """Créer une copie annotée et conserver l'original."""

        annotation = self.make_annotation()

        result = apply_human_annotation(
            self.train_candidate,
            annotation,
        )

        self.assertIsNot(
            result,
            self.train_candidate,
        )

        self.assertEqual(
            result.category,
            NegativeCategory.CLOUD,
        )

        self.assertEqual(
            result.review_status,
            ReviewStatus.VERIFIED,
        )

        self.assertEqual(
            result.annotation_source,
            f"human:{annotation.annotation_id}",
        )

        self.assertTrue(result.is_hard_negative)
        self.assertTrue(result.eligible_for_training)

        # Vérifier que le candidat brut reste intact.
        self.assertEqual(
            self.train_candidate.category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            self.train_candidate.review_status,
            ReviewStatus.PENDING,
        )

        self.assertIsNone(
            self.train_candidate.annotation_source
        )

    def test_candidate_id_stable_after_annotation(self):
        """Préserver l'identité de la détection après annotation."""

        annotation = self.make_annotation()

        result = apply_human_annotation(
            self.train_candidate,
            annotation,
        )

        self.assertEqual(
            generate_candidate_id(result),
            generate_candidate_id(self.train_candidate),
        )

    def test_apply_ambiguous_annotation(self):
        """Appliquer une décision ambiguë sans autoriser le train."""

        annotation = self.make_annotation(
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
        )

        result = apply_human_annotation(
            self.train_candidate,
            annotation,
        )

        self.assertEqual(
            result.review_status,
            ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(result.is_hard_negative)
        self.assertFalse(result.eligible_for_training)

    def test_apply_synthetic_annotation_rejected(self):
        """Bloquer la conversion des annotations synthétiques."""

        annotation = self.make_annotation(
            prediction_source="synthetic"
        )

        with self.assertRaises(ValueError):
            apply_human_annotation(
                self.train_candidate,
                annotation,
            )

    def test_apply_val_annotation(self):
        """Conserver la partition VAL après annotation."""

        annotation = self.make_annotation(
            candidate=self.val_candidate
        )

        result = apply_human_annotation(
            self.val_candidate,
            annotation,
        )

        self.assertEqual(
            result.split,
            DatasetSplit.VAL,
        )

        self.assertFalse(result.eligible_for_training)

    # =====================================================
    # 11. Éligibilité scientifique
    # =====================================================

    def test_verified_train_negative_eligible(self):
        """Autoriser un négatif vérifié du TRAIN."""

        annotation = self.make_annotation()

        self.assertTrue(
            is_eligible_for_training(
                self.train_candidate,
                annotation,
            )
        )

        self.assertFalse(
            is_eligible_for_validation(
                self.train_candidate,
                annotation,
            )
        )

    def test_verified_train_smoke_eligible(self):
        """Autoriser également les exemples positifs vérifiés."""

        annotation = self.make_annotation(
            category=NegativeCategory.SMOKE
        )

        self.assertTrue(
            is_eligible_for_training(
                self.train_candidate,
                annotation,
            )
        )

    def test_verified_val_eligible(self):
        """Réserver les annotations VAL à la validation."""

        annotation = self.make_annotation(
            candidate=self.val_candidate
        )

        self.assertFalse(
            is_eligible_for_training(
                self.val_candidate,
                annotation,
            )
        )

        self.assertTrue(
            is_eligible_for_validation(
                self.val_candidate,
                annotation,
            )
        )

    def test_ambiguous_train_not_eligible(self):
        """Exclure les cas ambigus de l'entraînement."""

        annotation = self.make_annotation(
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(
            is_eligible_for_training(
                self.train_candidate,
                annotation,
            )
        )

    def test_ambiguous_val_not_eligible(self):
        """Exclure les cas ambigus de la validation."""

        annotation = self.make_annotation(
            candidate=self.val_candidate,
            category=NegativeCategory.UNKNOWN,
            review_status=ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(
            is_eligible_for_validation(
                self.val_candidate,
                annotation,
            )
        )

    def test_synthetic_train_not_eligible(self):
        """Exclure les prédictions synthétiques du TRAIN réel."""

        annotation = self.make_annotation(
            prediction_source="synthetic"
        )

        self.assertFalse(
            is_eligible_for_training(
                self.train_candidate,
                annotation,
            )
        )

    def test_synthetic_val_not_eligible(self):
        """Exclure les prédictions synthétiques du VAL réel."""

        annotation = self.make_annotation(
            candidate=self.val_candidate,
            prediction_source="synthetic",
        )

        self.assertFalse(
            is_eligible_for_validation(
                self.val_candidate,
                annotation,
            )
        )

    def test_training_binding_mismatch_rejected(self):
        """Refuser une mauvaise association pendant le contrôle."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            is_eligible_for_training(
                self.val_candidate,
                annotation,
            )

    def test_validation_binding_mismatch_rejected(self):
        """Refuser une annotation étrangère au candidat VAL."""

        annotation = self.make_annotation()

        with self.assertRaises(ValueError):
            is_eligible_for_validation(
                self.val_candidate,
                annotation,
            )

    def test_test_training_rejected(self):
        """Interdire le TEST même avec une annotation construite."""

        annotation = replace(
            self.make_annotation(),
            candidate_id=generate_candidate_id(
                self.test_candidate
            ),
        )

        with self.assertRaises(ValueError):
            is_eligible_for_training(
                self.test_candidate,
                annotation,
            )

    def test_test_validation_rejected(self):
        """Interdire le TEST dans le workflow de validation."""

        annotation = replace(
            self.make_annotation(),
            candidate_id=generate_candidate_id(
                self.test_candidate
            ),
        )

        with self.assertRaises(ValueError):
            is_eligible_for_validation(
                self.test_candidate,
                annotation,
            )


# Permettre l'exécution directe du fichier de tests.
if __name__ == "__main__":
    unittest.main(verbosity=2)
