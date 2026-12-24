'''
Tests de liaison de provenance M2/M4.

Les fixtures sont synthetiques et ne doivent jamais
etre utilisees pour constituer un dataset reel.
'''

from __future__ import annotations

import csv
import json
import unittest

from dataclasses import replace

from PIL import Image

import test_m2_real_connector as fixtures

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.coordinate_transform import (
    ImageDimensions,
)

from src.false_alarms.candidate_export import (
    compute_file_sha256,
)

from src.false_alarms.mining_pipeline import (
    run_mining_pipeline,
)

from src.false_alarms.provenance_binding import (
    FrameBinding,
    BoundMiningRun,
    load_frame_bindings,
    load_bound_mining_run,
    validate_mining_binding,
    require_bound_candidate,
    load_bound_image,
    extract_bound_roi,
    parse_original_dimension,
)


# =========================================================
# 1. Fixtures communes
# =========================================================

class TestProvenanceBinding(unittest.TestCase):
    '''Tester la liaison entre conversion, mining et ROI.'''

    def setUp(self):
        # Reutiliser les fixtures deja validees sans
        # heriter des 72 tests du connecteur.
        self.fixture = fixtures.TestM2RealConnector()

        # Executer les nettoyages meme en cas d'echec.
        self.addCleanup(self.fixture.doCleanups)

        self.fixture.setUp()

        self.f = self.fixture

        self.conversion_dir = self.f.output_dir

        self.mining_dir = self.f.root / "mining"

        # Produire une conversion VAL controlee.
        self.report = self.f.run_val_connector()

        # Executer le pipeline M4 existant.
        run_mining_pipeline(
            manifest_path=(
                self.conversion_dir
                / "selected_manifest.csv"
            ),
            predictions_path=(
                self.conversion_dir
                / "normalized_predictions.jsonl"
            ),
            output_dir=self.mining_dir,
            model_version=(
                self.f.val_provenance.model_version
            ),
            min_confidence=0.10,
            prediction_source="m2",
        )

        # Les declarations M2 sont uniquement des fixtures.
        # Elles ne constituent pas des predictions reelles.
        self.conversion_hash = compute_file_sha256(
            self.conversion_dir
            / "conversion_report.json"
        )

        self.mining_hash = compute_file_sha256(
            self.mining_dir
            / "mining_report.json"
        )

        self.bound = self.load_bound_run()

        self.loaded = (
            self.bound.mining_run.val_candidates[0]
        )

        self.key = (
            self.f.val_sequence,
            self.f.val_file,
        )

    def load_bound_run(self, **overrides):
        '''Charger le run avec ses empreintes de reference.'''

        arguments = {
            "conversion_dir": self.conversion_dir,
            "mining_dir": self.mining_dir,
            "expected_conversion_report_sha256": (
                self.conversion_hash
            ),
            "expected_mining_report_sha256": (
                self.mining_hash
            ),
        }

        arguments.update(overrides)

        return load_bound_mining_run(**arguments)

    def read_provenance(self):
        '''Lire les lignes du CSV de provenance.'''

        path = (
            self.conversion_dir
            / "frame_provenance.csv"
        )

        with path.open(
            encoding="utf-8",
            newline="",
        ) as stream:

            reader = csv.DictReader(stream)

            return (
                path,
                reader.fieldnames,
                list(reader),
            )

    def modify_provenance(self, modifier):
        '''
        Modifier volontairement une fixture CSV.

        Recalculer son hash dans un rapport de test
        afin de tester les controles semantiques,
        independamment du controle cryptographique.
        '''

        path, columns, rows = self.read_provenance()

        modifier(rows)

        with path.open(
            "w",
            encoding="utf-8",
            newline="",
        ) as stream:

            writer = csv.DictWriter(
                stream,
                fieldnames=columns,
            )

            writer.writeheader()
            writer.writerows(rows)

        report = json.loads(
            json.dumps(self.report)
        )

        report["export_files"][
            "frame_provenance.csv"
        ]["sha256"] = compute_file_sha256(path)

        return path, report

    # =====================================================
    # 2. Contrats de provenance
    # =====================================================

    def test_valid_bound_run(self):
        '''Verifier le chargement complet du run.'''

        self.assertIsInstance(
            self.bound,
            BoundMiningRun,
        )

        self.assertEqual(
            self.bound.total_candidates,
            1,
        )

        self.assertEqual(
            self.bound.conversion_report_sha256,
            self.conversion_hash,
        )

    def test_valid_frame_binding(self):
        '''Verifier le rattachement de l'image originale.'''

        binding = self.bound.frame_bindings[self.key]

        self.assertIsInstance(
            binding,
            FrameBinding,
        )

        self.assertEqual(
            binding.image_sha256,
            compute_file_sha256(self.f.val_image),
        )

        self.assertEqual(
            binding.split,
            DatasetSplit.VAL,
        )

        self.assertEqual(
            binding.original_dimensions,
            self.f.val_dimensions,
        )

    def test_immutable_binding_mapping(self):
        '''Interdire la modification directe des bindings.'''

        with self.assertRaises(TypeError):

            self.bound.frame_bindings[self.key] = None

    def test_invalid_frame_hash_rejected(self):
        '''Refuser une empreinte image incorrecte.'''

        binding = self.bound.frame_bindings[self.key]

        with self.assertRaises(ValueError):

            replace(
                binding,
                image_sha256="invalid",
            )

    def test_test_frame_binding_rejected(self):
        '''Interdire une provenance TEST.'''

        binding = self.bound.frame_bindings[self.key]

        with self.assertRaises(ValueError):

            replace(
                binding,
                split=DatasetSplit.TEST,
            )

    def test_negative_box_count_rejected(self):
        '''Refuser un nombre negatif de boxes.'''

        binding = self.bound.frame_bindings[self.key]

        with self.assertRaises(ValueError):

            replace(
                binding,
                boxes_count=-1,
            )

    def test_integer_dimension_serialization(self):
        '''Accepter les dimensions entieres de Pandas.'''

        self.assertEqual(
            parse_original_dimension("3072", "width"),
            3072,
        )

        self.assertEqual(
            parse_original_dimension("3072.0", "width"),
            3072,
        )

    def test_fractional_dimension_rejected(self):
        '''Refuser une dimension non entiere.'''

        with self.assertRaises(ValueError):

            parse_original_dimension(
                "3072.5",
                "width",
            )

    # =====================================================
    # 3. Integrite des rapports et des exports
    # =====================================================

    def test_wrong_conversion_hash_rejected(self):
        '''Refuser une empreinte de conversion incorrecte.'''

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run(
                expected_conversion_report_sha256=(
                    "b" * 64
                )
            )

    def test_wrong_mining_hash_rejected(self):
        '''Refuser une empreinte de mining incorrecte.'''

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run(
                expected_mining_report_sha256=(
                    "c" * 64
                )
            )

    def test_modified_conversion_report_rejected(self):
        '''Detecter une modification du rapport M2.'''

        path = (
            self.conversion_dir
            / "conversion_report.json"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as stream:

            stream.write("\n")

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run()

    def test_modified_normalized_predictions_rejected(self):
        '''Detecter une modification des predictions.'''

        path = (
            self.conversion_dir
            / "normalized_predictions.jsonl"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as stream:

            stream.write("\n")

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run()

    def test_modified_manifest_rejected(self):
        '''Detecter une modification du manifest.'''

        path = (
            self.conversion_dir
            / "selected_manifest.csv"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as stream:

            stream.write("\n")

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run()

    def test_modified_frame_provenance_rejected(self):
        '''Detecter une modification du CSV de provenance.'''

        path = (
            self.conversion_dir
            / "frame_provenance.csv"
        )

        with path.open(
            "a",
            encoding="utf-8",
        ) as stream:

            stream.write("\n")

        with self.assertRaises((ValueError, RuntimeError)):

            self.load_bound_run()

    # =====================================================
    # 4. Validation semantique du CSV
    # =====================================================

    def test_duplicate_frame_rejected(self):
        '''Refuser une provenance dupliquee.'''

        path, report = self.modify_provenance(
            lambda rows: rows.append(dict(rows[0]))
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_invalid_scale_rejected(self):
        '''Refuser un facteur de conversion incoherent.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update(
                {"scale_x": "2.0"}
            )
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_nonfinite_scale_rejected(self):
        '''Refuser un facteur non fini.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update(
                {"scale_y": "nan"}
            )
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_invalid_status_rejected(self):
        '''Refuser un statut de provenance inconnu.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update(
                {"status": "unknown"}
            )
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_selected_with_exclusion_reason_rejected(self):
        '''Refuser une selection contradictoire.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update({
                "reason": "missing_physical_image"
            })
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_wrong_box_count_rejected(self):
        '''Verifier la conservation des boxes.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update(
                {"boxes_count": "999"}
            )
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    def test_wrong_partition_rejected(self):
        '''Refuser une partition incoherente.'''

        path, report = self.modify_provenance(
            lambda rows: rows[0].update(
                {"split": "test"}
            )
        )

        with self.assertRaises(ValueError):

            load_frame_bindings(path, report)

    # =====================================================
    # 5. Correspondance conversion et mining
    # =====================================================

    def test_model_version_mismatch_rejected(self):
        '''Refuser deux versions de modele differentes.'''

        run = replace(
            self.bound.mining_run,
            model_version="another-model",
        )

        with self.assertRaises(ValueError):

            validate_mining_binding(
                run,
                self.report,
            )

    def test_manifest_hash_mismatch_rejected(self):
        '''Refuser un mining issu d'un autre manifest.'''

        run = replace(
            self.bound.mining_run,
            manifest_sha256="b" * 64,
        )

        with self.assertRaises(ValueError):

            validate_mining_binding(
                run,
                self.report,
            )

    def test_predictions_hash_mismatch_rejected(self):
        '''Refuser un mining issu d'autres predictions.'''

        run = replace(
            self.bound.mining_run,
            predictions_sha256="c" * 64,
        )

        with self.assertRaises(ValueError):

            validate_mining_binding(
                run,
                self.report,
            )

    def test_synthetic_run_rejected(self):
        '''Refuser un run declare synthetique.'''

        run = replace(
            self.bound.mining_run,
            prediction_source="synthetic",
        )

        with self.assertRaises(ValueError):

            validate_mining_binding(
                run,
                self.report,
            )

    # =====================================================
    # 6. Appartenance des candidats
    # =====================================================

    def test_valid_candidate_membership(self):
        '''Verifier un candidat appartenant au run.'''

        binding = require_bound_candidate(
            self.bound,
            self.loaded,
        )

        self.assertEqual(
            binding.key,
            self.key,
        )

    def test_foreign_candidate_rejected(self):
        '''Refuser un candidat absent du run.'''

        foreign = replace(
            self.loaded,
            candidate_id="m4_" + "f" * 64,
        )

        with self.assertRaises(ValueError):

            require_bound_candidate(
                self.bound,
                foreign,
            )

    def test_modified_candidate_rejected(self):
        '''Refuser un candidat modifie apres chargement.'''

        modified = replace(
            self.loaded,
            image_width=self.loaded.image_width + 1,
        )

        with self.assertRaises(ValueError):

            require_bound_candidate(
                self.bound,
                modified,
            )

    def test_missing_frame_binding_rejected(self):
        '''Refuser un candidat sans provenance image.'''

        with self.assertRaises(ValueError):

            BoundMiningRun(
                mining_run=self.bound.mining_run,
                conversion_report_sha256=(
                    self.conversion_hash
                ),
                frame_bindings={},
            )

    def test_candidate_count_exceeds_boxes_rejected(self):
        '''Refuser plus de candidats que de boxes sources.'''

        binding = replace(
            self.bound.frame_bindings[self.key],
            boxes_count=0,
        )

        with self.assertRaises(ValueError):

            BoundMiningRun(
                mining_run=self.bound.mining_run,
                conversion_report_sha256=(
                    self.conversion_hash
                ),
                frame_bindings={
                    self.key: binding,
                },
            )

    # =====================================================
    # 7. Integrite physique et extraction ROI
    # =====================================================

    def test_load_bound_image(self):
        '''Charger les octets de l'image de reference.'''

        image = load_bound_image(
            self.bound,
            self.loaded,
            image_root=self.f.image_root,
        )

        self.assertEqual(
            image.image_sha256,
            self.bound.frame_bindings[
                self.key
            ].image_sha256,
        )

    def test_same_dimension_replacement_rejected(self):
        '''Detecter une substitution a dimensions egales.'''

        # Remplacer l'image par un JPEG valide
        # ayant exactement la meme resolution.
        with Image.new(
            "RGB",
            self.f.val_dimensions.as_tuple(),
            color=(255, 0, 0),
        ) as image:

            image.save(
                self.f.val_image,
                format="JPEG",
            )

        with self.assertRaises(ValueError):

            load_bound_image(
                self.bound,
                self.loaded,
                image_root=self.f.image_root,
            )

    def test_bound_roi_extraction(self):
        '''Extraire une ROI depuis les octets verifies.'''

        roi = extract_bound_roi(
            self.bound,
            self.loaded,
            image_root=self.f.image_root,
        )

        self.assertEqual(
            roi.candidate_id,
            self.loaded.candidate_id,
        )

        self.assertEqual(
            roi.image_sha256,
            self.bound.frame_bindings[
                self.key
            ].image_sha256,
        )

        self.assertEqual(
            roi.mining_report_sha256,
            self.mining_hash,
        )

        self.assertEqual(
            roi.manifest_sha256,
            self.loaded.manifest_sha256,
        )

        self.assertEqual(
            roi.predictions_sha256,
            self.loaded.predictions_sha256,
        )

        self.assertTrue(
            roi.roi_png.startswith(b"\x89PNG")
        )

        self.assertTrue(
            roi.context_png.startswith(b"\x89PNG")
        )

        self.assertTrue(
            roi.overview_png.startswith(b"\x89PNG")
        )

    def test_modified_image_roi_rejected(self):
        '''Interdire une ROI issue d'une image remplacee.'''

        with Image.new(
            "RGB",
            self.f.val_dimensions.as_tuple(),
            color=(0, 255, 0),
        ) as image:

            image.save(
                self.f.val_image,
                format="JPEG",
            )

        with self.assertRaises(ValueError):

            extract_bound_roi(
                self.bound,
                self.loaded,
                image_root=self.f.image_root,
            )

    def test_missing_image_rejected(self):
        '''Refuser une image supprimee apres conversion.'''

        self.f.val_image.unlink()

        with self.assertRaises((ValueError, OSError)):

            load_bound_image(
                self.bound,
                self.loaded,
                image_root=self.f.image_root,
            )

    def test_extraction_does_not_create_human_labels(self):
        '''Preserver le statut non annote du candidat.'''

        extract_bound_roi(
            self.bound,
            self.loaded,
            image_root=self.f.image_root,
        )

        candidate = self.loaded.candidate

        self.assertEqual(
            candidate.category.value,
            "unknown",
        )

        self.assertEqual(
            candidate.review_status.value,
            "pending",
        )

        self.assertFalse(
            candidate.eligible_for_training
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
