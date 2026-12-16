"""
Tests unitaires du protocole temporel commun M2/M3/M4.

Verification des periodes, de l'isolation des jours,
de la conservation des donnees et des cas invalides.
"""

import unittest

import pandas as pd

from src.data.figlib.fire_split import (
    split_by_event_day,
    split_by_fire,
)


class TestTemporalSplit(unittest.TestCase):

    def setUp(self):
        """Construire un jeu de donnees synthetique."""

        self.df = pd.DataFrame({
            "sequence_id": [
                "20160101_FIRE_rm-n-mobo-c",
                "20211231_Alpha_rm-n-mobo-c",
                "20220101_Beta_rm-n-mobo-c",
                "20231231_Gamma_rm-n-mobo-c",
                "20240101_Delta_rm-n-mobo-c",
                "20261231_Epsilon_rm-n-mobo-c",
            ],
            "fire_id": [pd.NA] * 6,
            "split": [pd.NA] * 6,
            "smoke_present": [pd.NA] * 6,
            "image_count": [81, 41, 81, 41, 81, 41],
        })

    def test_temporal_boundaries(self):
        """Verifier toutes les bornes des periodes."""

        result = split_by_event_day(self.df)

        self.assertEqual(
            result["split"].tolist(),
            ["train", "train", "val", "val", "test", "test"],
        )

    def test_event_day_extraction(self):
        """Verifier l'extraction exacte des dates."""

        result = split_by_event_day(self.df)

        self.assertEqual(
            result["event_day"].tolist(),
            [
                "20160101",
                "20211231",
                "20220101",
                "20231231",
                "20240101",
                "20261231",
            ],
        )

    def test_same_day_multiple_cameras(self):
        """Garder les cameras du meme jour ensemble."""

        df = pd.DataFrame({
            "sequence_id": [
                "20220604_Alpha_rm-n-mobo-c",
                "20220604_Alpha_pi-s-mobo-c",
                "20220604_Beta_ml-n-mobo-c",
            ],
        })

        result = split_by_event_day(df)

        self.assertEqual(
            result["event_day"].nunique(), 1
        )

        self.assertEqual(
            result["split"].tolist(),
            ["val", "val", "val"],
        )

    def test_multiple_images_same_sequence(self):
        """Conserver toutes les images d'une sequence."""

        df = pd.DataFrame({
            "sequence_id": [
                "20240101_FIRE_rm-n-mobo-c"
            ] * 3,
            "filename": ["a.jpg", "b.jpg", "c.jpg"],
        })

        result = split_by_event_day(df)

        self.assertEqual(len(result), 3)

        self.assertEqual(
            result["split"].tolist(),
            ["test"] * 3,
        )

        self.assertEqual(
            result["filename"].tolist(),
            df["filename"].tolist(),
        )

    def test_hyphen_identifier(self):
        """Accepter les identifiants avec tirets."""

        df = pd.DataFrame({
            "sequence_id": [
                "20220604-WILDLAND-DRILLS-rm-n-mobo-c",
            ],
        })

        result = split_by_event_day(df)

        self.assertEqual(
            result.iloc[0]["event_day"], "20220604"
        )

        self.assertEqual(
            result.iloc[0]["split"], "val"
        )

    def test_timestamp_identifier(self):
        """Accepter les identifiants avec horodatage."""

        df = pd.DataFrame({
            "sequence_id": [
                "20240101.123000-FIRE-rm-n-mobo-c",
            ],
        })

        result = split_by_event_day(df)

        self.assertEqual(
            result.iloc[0]["event_day"], "20240101"
        )

        self.assertEqual(
            result.iloc[0]["split"], "test"
        )

    def test_input_preservation(self):
        """Ne jamais modifier le dataframe original."""

        original = self.df.copy(deep=True)

        split_by_event_day(self.df)

        pd.testing.assert_frame_equal(
            self.df, original
        )

    def test_original_columns_preserved(self):
        """Conserver les colonnes hors affectation split."""

        result = split_by_event_day(self.df)

        columns = [
            col for col in self.df.columns
            if col != "split"
        ]

        pd.testing.assert_frame_equal(
            result[columns],
            self.df[columns],
        )

    def test_unknown_labels_preserved(self):
        """Ne pas inventer de labels ou de fire_id."""

        result = split_by_event_day(self.df)

        self.assertTrue(
            result["fire_id"].isna().all()
        )

        self.assertTrue(
            result["smoke_present"].isna().all()
        )

    def test_confirmed_fire_ids_preserved(self):
        """Conserver les identifiants deja confirmes."""

        df = self.df.copy()

        df["fire_id"] = [
            f"FIRE_{i}" for i in range(len(df))
        ]

        result = split_by_event_day(df)

        pd.testing.assert_series_equal(
            result["fire_id"],
            df["fire_id"],
        )

    def test_order_independence(self):
        """Garantir un resultat independant de l'ordre."""

        first = split_by_event_day(self.df)

        second = split_by_event_day(
            self.df.sample(frac=1, random_state=42)
        )

        pd.testing.assert_frame_equal(
            first.sort_values("sequence_id")
            .reset_index(drop=True),
            second.sort_values("sequence_id")
            .reset_index(drop=True),
        )

    def test_single_period_allowed(self):
        """Accepter un manifeste local incomplet."""

        df = self.df.iloc[:2].copy()

        result = split_by_event_day(df)

        self.assertEqual(
            result["split"].tolist(),
            ["train", "train"],
        )

    def test_missing_sequence_column(self):
        """Refuser une colonne obligatoire absente."""

        with self.assertRaises(ValueError):
            split_by_event_day(
                pd.DataFrame({"image_count": [81]})
            )

    def test_empty_dataset(self):
        """Refuser un dataset vide."""

        with self.assertRaises(ValueError):
            split_by_event_day(
                self.df.iloc[:0]
            )

    def test_missing_sequence_identifier(self):
        """Refuser un identifiant manquant."""

        df = self.df.copy()

        df.loc[0, "sequence_id"] = pd.NA

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_invalid_identifier(self):
        """Refuser un identifiant mal forme."""

        df = pd.DataFrame({
            "sequence_id": ["invalid_sequence"],
        })

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_invalid_calendar_date(self):
        """Refuser une date inexistante."""

        df = pd.DataFrame({
            "sequence_id": [
                "20230230_FIRE_rm-n-mobo-c",
            ],
        })

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_year_outside_protocol(self):
        """Refuser les annees hors protocole."""

        for year in [2015, 2027]:

            with self.subTest(year=year):

                df = pd.DataFrame({
                    "sequence_id": [
                        f"{year}0101_FIRE_rm-n-mobo-c"
                    ],
                })

                with self.assertRaises(ValueError):
                    split_by_event_day(df)

    def test_existing_event_day(self):
        """Refuser un event_day deja present."""

        df = self.df.copy()

        df["event_day"] = "20200101"

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_existing_split(self):
        """Refuser l'ecrasement d'un split existant."""

        df = self.df.copy()

        df["split"] = "train"

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_partially_assigned_split(self):
        """Refuser les affectations partielles."""

        df = self.df.copy()

        df.loc[0, "split"] = "train"

        with self.assertRaises(ValueError):
            split_by_event_day(df)

    def test_legacy_split_compatibility(self):
        """Verifier que le split historique reste utilisable."""

        df = pd.DataFrame({
            "fire_id": [
                "A", "A", "B", "C", "D", "E", "F"
            ],
        })

        result = split_by_fire(df)

        self.assertEqual(
            set(result["split"]),
            {"train", "val", "test"},
        )

        self.assertFalse(
            result.groupby("fire_id")["split"]
            .nunique()
            .gt(1)
            .any()
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
