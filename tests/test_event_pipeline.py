"""Tests unitaires et integration du pipeline evenementiel FIgLib."""

import contextlib
import io
import tempfile
import unittest

from pathlib import Path

import pandas as pd

from src.data.figlib.fire_events import (
    parse_sequence_identifier,
    build_candidate_events,
)

from src.data.figlib.event_links import (
    normalize_event_name,
    detect_potential_links,
)

from src.data.figlib.leakage_groups import (
    build_leakage_groups,
)

from src.data.figlib.provisional_split import (
    build_provisional_split,
    project_provisional_split,
)

from src.data.figlib.event_pipeline import (
    enrich_manifest,
    run_event_pipeline,
)


class TestFiglibEventPipeline(unittest.TestCase):
    """Verifier les modules sur un inventaire synthetique."""

    def setUp(self):
        """Construire des donnees independantes du dataset reel."""

        self.inventory = pd.DataFrame({
            "sequence_id": [
                "20200101_Alpha_rm-n-mobo-c",
                "20200101_Alpha_rm-n-mobo-m",
                "20200102_Alpha_pi-s-mobo-c",
                "20200201_FIRE_rm-n-mobo-c",
                "20200201_Beta_pi-s-mobo-c",
                "20200301_Gamma_rm-n-mobo-c",
                "20200401_Delta_pi-s-mobo-c",
                "20200501_Epsilon_rm-n-mobo-c",
            ],
            "image_count": [
                81, 81, 81, 41, 41, 81, 81, 81
            ],
            "status": ["success"] * 8,
        })

        # Creer les groupes candidats et les liens potentiels.
        self.events = build_candidate_events(self.inventory)

        self.links = detect_potential_links(self.events)

        self.grouped = build_leakage_groups(
            self.events,
            self.links,
        )

        # Creer un petit manifest avec annotations partielles.
        self.manifest = pd.DataFrame({
            "sequence_id": self.inventory[
                "sequence_id"
            ].tolist(),
            "filename": [
                "1577836800_+00000.jpg"
            ] * 8,
            "fire_id": [pd.NA] * 8,
            "split": [pd.NA] * 8,
            "smoke_present": [pd.NA] * 8,
            "has_official_bbox": [
                True, False, False, True,
                False, False, False, False,
            ],
        })

    # =====================================================
    # TESTS DU MODULE FIRE_EVENTS
    # =====================================================

    def test_01_standard_identifier(self):
        """Verifier un identifiant standard."""

        result = parse_sequence_identifier(
            "20200101_Alpha_rm-n-mobo-c"
        )

        self.assertEqual(result["date"], "20200101")
        self.assertEqual(result["normalized_name"], "alpha")
        self.assertEqual(result["camera"], "rm-n-mobo-c")
        self.assertEqual(result["camera_base"], "rm-n-mobo")
        self.assertEqual(
            result["candidate_event_id"],
            "20200101_alpha",
        )

    def test_02_timestamp_identifier(self):
        """Verifier un identifiant avec heure."""

        result = parse_sequence_identifier(
            "20200101.123456_Alpha_rm-n-mobo-c"
        )

        self.assertEqual(result["time"], "123456")

    def test_03_hyphen_identifier(self):
        """Verifier un nom compose avec separateurs."""

        result = parse_sequence_identifier(
            "20200101-WILDLAND-DRILLS-rm-n-mobo-c"
        )

        self.assertEqual(
            result["normalized_name"],
            "wildland-drills",
        )

        self.assertEqual(
            result["camera"],
            "rm-n-mobo-c",
        )

    def test_04_invalid_identifier(self):
        """Refuser un identifiant invalide."""

        with self.assertRaises(ValueError):
            parse_sequence_identifier("invalid_sequence")

    def test_05_invalid_date(self):
        """Refuser une date impossible."""

        with self.assertRaises(ValueError):
            parse_sequence_identifier(
                "20200230_Alpha_rm-n-mobo-c"
            )

    def test_06_candidate_conservation(self):
        """Verifier la conservation des sequences et images."""

        self.assertEqual(len(self.events), 8)

        self.assertEqual(
            self.events["image_count"].sum(),
            self.inventory["image_count"].sum(),
        )

        self.assertEqual(
            self.events["candidate_event_id"].nunique(),
            7,
        )

        self.assertTrue(
            self.events["fire_id"].isna().all()
        )

    def test_07_duplicate_sequence(self):
        """Refuser les sequences dupliquees."""

        invalid = pd.concat(
            [self.inventory, self.inventory.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            build_candidate_events(invalid)

    def test_08_invalid_image_count(self):
        """Refuser un nombre negatif d'images."""

        invalid = self.inventory.copy()

        invalid.loc[0, "image_count"] = -1

        with self.assertRaises(ValueError):
            build_candidate_events(invalid)

    # =====================================================
    # TESTS DU MODULE EVENT_LINKS
    # =====================================================

    def test_09_name_normalization(self):
        """Verifier la normalisation des variantes."""

        self.assertEqual(
            normalize_event_name("Alpha-nightime"),
            normalize_event_name("Alpha"),
        )

        self.assertEqual(
            normalize_event_name("Alpha-0921"),
            normalize_event_name("Alpha"),
        )

    def test_10_same_name_across_dates(self):
        """Detecter un nom commun sur plusieurs dates."""

        selected = self.links.loc[
            self.links["reason"]
            == "same_name_across_dates"
        ]

        self.assertEqual(len(selected), 1)

    def test_11_generic_named_same_date(self):
        """Detecter un nom generique proche d'un nom connu."""

        selected = self.links.loc[
            self.links["reason"]
            == "generic_named_same_date"
        ]

        self.assertEqual(len(selected), 1)

    def test_12_generic_temporal_proximity(self):
        """Detecter deux candidats generiques proches."""

        inventory = pd.DataFrame({
            "sequence_id": [
                "20200101_FIRE_rm-n-mobo-c",
                "20200102_FIRE_pi-s-mobo-c",
            ],
            "image_count": [81, 81],
            "status": ["success", "success"],
        })

        events = build_candidate_events(inventory)

        links = detect_potential_links(
            events,
            generic_max_days=1,
        )

        self.assertEqual(len(links), 1)

        self.assertEqual(
            links.iloc[0]["reason"],
            "generic_temporal_proximity",
        )

    def test_13_invalid_temporal_threshold(self):
        """Refuser un seuil temporel negatif."""

        with self.assertRaises(ValueError):
            detect_potential_links(
                self.events,
                generic_max_days=-1,
            )

    def test_14_links_reproducibility(self):
        """Verifier l'independance de l'ordre des entrees."""

        shuffled = detect_potential_links(
            self.events.sample(
                frac=1,
                random_state=42,
            )
        )

        pd.testing.assert_frame_equal(
            self.links,
            shuffled,
        )

    # =====================================================
    # TESTS DU MODULE LEAKAGE_GROUPS
    # =====================================================

    def test_15_group_conservation(self):
        """Verifier la conservation des donnees groupees."""

        self.assertEqual(len(self.grouped), 8)

        self.assertEqual(
            self.grouped["leakage_group_id"].nunique(),
            5,
        )

        self.assertEqual(
            self.grouped["image_count"].sum(),
            self.events["image_count"].sum(),
        )

    def test_16_linked_candidates_same_group(self):
        """Verifier que les candidats lies restent ensemble."""

        mapping = (
            self.grouped
            .drop_duplicates("candidate_event_id")
            .set_index("candidate_event_id")
            ["leakage_group_id"]
            .to_dict()
        )

        for row in self.links.itertuples(index=False):

            self.assertEqual(
                mapping[row.candidate_a],
                mapping[row.candidate_b],
            )

    def test_17_unknown_candidate_link(self):
        """Refuser un lien vers un candidat inconnu."""

        invalid = self.links.copy()

        invalid.loc[0, "candidate_a"] = "unknown"

        with self.assertRaises(ValueError):
            build_leakage_groups(
                self.events,
                invalid,
            )

    def test_18_duplicate_link(self):
        """Refuser les liens dupliques."""

        invalid = pd.concat(
            [self.links, self.links.iloc[[0]]],
            ignore_index=True,
        )

        with self.assertRaises(ValueError):
            build_leakage_groups(
                self.events,
                invalid,
            )

    def test_19_group_reproducibility(self):
        """Verifier la stabilite des identifiants de groupes."""

        shuffled = build_leakage_groups(
            self.events.sample(
                frac=1,
                random_state=42,
            ),
            self.links.sample(
                frac=1,
                random_state=42,
            ),
        )

        pd.testing.assert_frame_equal(
            self.grouped.sort_values(
                "sequence_id"
            ).reset_index(drop=True),
            shuffled.sort_values(
                "sequence_id"
            ).reset_index(drop=True),
        )

    # =====================================================
    # TESTS DU MODULE PROVISIONAL_SPLIT
    # =====================================================

    def test_20_global_split(self):
        """Verifier la presence des trois ensembles."""

        result = build_provisional_split(
            self.grouped,
            self.links,
        )

        self.assertEqual(
            set(result["provisional_split"]),
            {"train", "val", "test"},
        )

        self.assertEqual(len(result), 8)

        self.assertTrue(
            result["fire_id"].isna().all()
        )

    def test_21_no_group_crossing(self):
        """Interdire les groupes repartis entre les splits."""

        result = build_provisional_split(
            self.grouped,
            self.links,
        )

        for column in [
            "sequence_id",
            "candidate_event_id",
            "leakage_group_id",
        ]:

            self.assertFalse(
                result.groupby(column)
                ["provisional_split"]
                .nunique()
                .gt(1)
                .any()
            )

    def test_22_split_reproducibility(self):
        """Verifier la reproductibilite avec une graine fixe."""

        first = build_provisional_split(
            self.grouped,
            self.links,
            seed=42,
        )

        second = build_provisional_split(
            self.grouped.sample(
                frac=1,
                random_state=7,
            ),
            self.links,
            seed=42,
        )

        pd.testing.assert_frame_equal(
            first.sort_values(
                "sequence_id"
            ).reset_index(drop=True),
            second.sort_values(
                "sequence_id"
            ).reset_index(drop=True),
        )

    def test_23_invalid_ratios(self):
        """Refuser des proportions incoherentes."""

        with self.assertRaises(ValueError):
            build_provisional_split(
                self.grouped,
                self.links,
                train_ratio=0.90,
                val_ratio=0.20,
            )

    def test_24_input_preservation(self):
        """Verifier que le split ne modifie pas les entrees."""

        original_groups = self.grouped.copy(deep=True)

        original_links = self.links.copy(deep=True)

        build_provisional_split(
            self.grouped,
            self.links,
        )

        pd.testing.assert_frame_equal(
            self.grouped,
            original_groups,
        )

        pd.testing.assert_frame_equal(
            self.links,
            original_links,
        )

    def test_25_local_projection(self):
        """Verifier la conservation des annotations locales."""

        manifest = enrich_manifest(
            self.manifest,
            self.grouped,
        )

        global_split = build_provisional_split(
            self.grouped,
            self.links,
        )

        result = project_provisional_split(
            manifest,
            global_split,
        )

        self.assertEqual(len(result), 8)

        self.assertEqual(
            result["has_official_bbox"].sum(),
            2,
        )

        self.assertTrue(
            result["smoke_present"].isna().all()
        )

        self.assertTrue(
            result["split"].isna().all()
        )

        pd.testing.assert_frame_equal(
            result[manifest.columns],
            manifest,
        )

    # =====================================================
    # TESTS DU PIPELINE COMPLET
    # =====================================================

    def test_26_manifest_enrichment(self):
        """Verifier l'enrichissement sans perte de donnees."""

        result = enrich_manifest(
            self.manifest,
            self.grouped,
        )

        self.assertEqual(len(result), 8)

        self.assertTrue(
            result["leakage_group_id"].notna().all()
        )

        pd.testing.assert_frame_equal(
            result[self.manifest.columns],
            self.manifest,
        )

    def test_27_unmapped_manifest_sequence(self):
        """Refuser une sequence locale inconnue."""

        invalid = self.manifest.copy()

        invalid.loc[0, "sequence_id"] = "unknown"

        with self.assertRaises(ValueError):
            enrich_manifest(
                invalid,
                self.grouped,
            )

    def test_28_already_enriched_manifest(self):
        """Refuser un second enrichissement du manifest."""

        enriched = enrich_manifest(
            self.manifest,
            self.grouped,
        )

        with self.assertRaises(ValueError):
            enrich_manifest(
                enriched,
                self.grouped,
            )

    def test_29_complete_pipeline(self):
        """Verifier les dix rapports du pipeline complet."""

        # Utiliser un dossier temporaire sur le disque D.
        with tempfile.TemporaryDirectory(
            dir=Path.cwd()
        ) as directory:

            root = Path(directory)

            inventory_path = root / "inventory.csv"
            manifest_path = root / "manifest.csv"
            output_dir = root / "reports"

            self.inventory.to_csv(
                inventory_path,
                index=False,
            )

            self.manifest.to_csv(
                manifest_path,
                index=False,
            )

            # Masquer uniquement les affichages du pipeline.
            with contextlib.redirect_stdout(io.StringIO()):

                summary = run_event_pipeline(
                    inventory_path,
                    manifest_path,
                    output_dir,
                )

            self.assertEqual(summary["reports"], 10)
            self.assertEqual(summary["sequences"], 8)
            self.assertEqual(summary["local_images"], 8)
            self.assertEqual(summary["crossing_links"], 0)
            self.assertEqual(summary["confirmed_fire_ids"], 0)

            self.assertEqual(
                len(list(output_dir.glob("*.csv"))),
                10,
            )

            # Verifier la conservation des suffixes cameras.
            review = pd.read_csv(
                output_dir / "candidate_event_review.csv"
            )

            alpha = review.loc[
                review["candidate_event_id"]
                == "20200101_alpha"
            ].iloc[0]

            self.assertEqual(alpha["camera_count"], 1)

            self.assertEqual(
                alpha["cameras"],
                "rm-n-mobo-c | rm-n-mobo-m",
            )

    def test_30_no_report_overwrite(self):
        """Interdire l'ecrasement des rapports existants."""

        with tempfile.TemporaryDirectory(
            dir=Path.cwd()
        ) as directory:

            root = Path(directory)

            inventory_path = root / "inventory.csv"
            manifest_path = root / "manifest.csv"
            output_dir = root / "reports"

            self.inventory.to_csv(
                inventory_path,
                index=False,
            )

            self.manifest.to_csv(
                manifest_path,
                index=False,
            )

            output_dir.mkdir()

            existing = (
                output_dir / "candidate_event_sequences.csv"
            )

            existing.write_text(
                "protected content",
                encoding="utf-8",
            )

            with self.assertRaises(FileExistsError):

                run_event_pipeline(
                    inventory_path,
                    manifest_path,
                    output_dir,
                )

            self.assertEqual(
                existing.read_text(encoding="utf-8"),
                "protected content",
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)
