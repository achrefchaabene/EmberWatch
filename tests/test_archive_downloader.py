import gzip
import io
import tarfile
import unittest

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from PIL import Image

from src.data.figlib.archive_downloader import (
    validate_gzip_integrity,
    extract_archive,
    validate_existing_sequence,
    repair_partial_sequence,
    process_sequence,
)


MODULE = "src.data.figlib.archive_downloader"


class TestArchiveDownloader(unittest.TestCase):
    """Tester les archives FIgLib sans connexion reseau."""

    def setUp(self):

        # Creer un environnement temporaire portable.
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)

        self.root = Path(self.temp.name)

        self.output_root = self.root / "images"
        self.archive_root = self.root / "archives"

        self.output_root.mkdir()
        self.archive_root.mkdir()

        self.sequence_id = "20160604_FIRE_rm-n-mobo-c"

        self.filename1 = "1465063200_-02400.jpg"
        self.filename2 = "1465063260_-02340.jpg"

        self.expected = {
            self.filename1,
            self.filename2,
        }

        self.sequence_dir = (
            self.output_root / self.sequence_id
        )

        self.archive_path = (
            self.archive_root / f"{self.sequence_id}.tgz"
        )

        self.archive_url = (
            "https://cdn.hpwren.ucsd.edu/"
            "HPWREN-FIgLib-Data/Tar/"
            f"{self.sequence_id}.tgz"
        )

        # Generer une image JPEG valide.
        buffer = io.BytesIO()

        Image.new("RGB", (64, 64)).save(
            buffer,
            format="JPEG",
        )

        self.jpeg = buffer.getvalue()

    def create_archive(self, entries=None):

        # Construire une archive synthetique.
        if entries is None:

            entries = [
                (f"{self.sequence_id}/{name}", self.jpeg)
                for name in sorted(self.expected)
            ]

        with tarfile.open(self.archive_path, "w:gz") as archive:

            for name, content in entries:

                member = tarfile.TarInfo(name)
                member.size = len(content)

                archive.addfile(
                    member,
                    io.BytesIO(content),
                )

    def create_partial_sequence(self):

        # Preparer une sequence contenant une seule image.
        self.sequence_dir.mkdir()

        (self.sequence_dir / self.filename1).write_bytes(
            self.jpeg
        )

    def test_valid_gzip(self):

        self.create_archive()

        result = validate_gzip_integrity(
            self.archive_path
        )

        self.assertTrue(result["gzip_verified"])

    def test_truncated_gzip(self):

        self.create_archive()

        content = self.archive_path.read_bytes()

        self.archive_path.write_bytes(content[:-8])

        with self.assertRaises((EOFError, OSError)):

            validate_gzip_integrity(self.archive_path)

    def test_empty_gzip(self):

        with gzip.open(self.archive_path, "wb"):
            pass

        with self.assertRaises(ValueError):

            validate_gzip_integrity(self.archive_path)

    def test_gzip_size_limit(self):

        self.create_archive()

        with self.assertRaises(ValueError):

            validate_gzip_integrity(
                self.archive_path,
                max_bytes=10,
            )

    def test_valid_extraction(self):

        self.create_archive()

        result = extract_archive(
            self.sequence_id,
            self.archive_path,
            self.output_root,
            self.expected,
        )

        self.assertEqual(result["image_count"], 2)

        self.assertEqual(
            result["status"],
            "extracted",
        )

    def test_path_traversal_rejected(self):

        # Refuser une tentative de sortie du repertoire.
        self.create_archive([
            ("../unsafe.jpg", self.jpeg),
        ])

        with self.assertRaises(ValueError):

            extract_archive(
                self.sequence_id,
                self.archive_path,
                self.output_root,
                self.expected,
            )

        self.assertFalse(self.sequence_dir.exists())
        self.assertFalse((self.root / "unsafe.jpg").exists())

    def test_corrupt_image_rejected(self):

        self.create_archive([
            (
                f"{self.sequence_id}/{self.filename1}",
                b"invalid jpeg",
            ),
        ])

        with self.assertRaises((ValueError, OSError)):

            extract_archive(
                self.sequence_id,
                self.archive_path,
                self.output_root,
                self.expected,
            )

        self.assertFalse(self.sequence_dir.exists())

    def test_missing_expected_image(self):

        self.create_archive([
            (
                f"{self.sequence_id}/{self.filename1}",
                self.jpeg,
            ),
        ])

        with self.assertRaises(ValueError):

            extract_archive(
                self.sequence_id,
                self.archive_path,
                self.output_root,
                self.expected,
            )

        self.assertFalse(self.sequence_dir.exists())

    def test_partial_validation(self):

        self.create_partial_sequence()

        result = validate_existing_sequence(
            self.sequence_id,
            self.expected,
            self.output_root,
        )

        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["valid_count"], 1)
        self.assertEqual(result["missing_count"], 1)

    def test_partial_repair(self):

        self.create_partial_sequence()
        self.create_archive()

        original = (
            self.sequence_dir / self.filename1
        ).read_bytes()

        result = repair_partial_sequence(
            self.sequence_id,
            self.archive_path,
            self.expected,
            self.output_root,
        )

        self.assertEqual(result["status"], "repaired")
        self.assertEqual(result["added_count"], 1)
        self.assertEqual(result["final_count"], 2)

        self.assertEqual(
            (self.sequence_dir / self.filename1).read_bytes(),
            original,
        )

    def test_repair_hash_mismatch(self):

        # Generer une image valide mais differente.
        self.create_partial_sequence()
        self.create_archive()

        local_file = self.sequence_dir / self.filename1

        Image.new("RGB", (64, 64), "red").save(
            local_file,
            format="JPEG",
        )

        original = local_file.read_bytes()

        with self.assertRaises(ValueError):

            repair_partial_sequence(
                self.sequence_id,
                self.archive_path,
                self.expected,
                self.output_root,
            )

        self.assertEqual(local_file.read_bytes(), original)

        self.assertFalse(
            (self.sequence_dir / self.filename2).exists()
        )

    def run_pipeline_case(
        self,
        local_status,
        has_archive,
        expected_action,
        expected_status,
    ):

        # Preparer l'etat initial de la sequence.
        if local_status != "missing":

            self.create_partial_sequence()

        if local_status == "complete":

            (self.sequence_dir / self.filename2).write_bytes(
                self.jpeg
            )

        elif local_status == "invalid":

            (self.sequence_dir / self.filename2).write_bytes(
                b"invalid jpeg"
            )

        if has_archive:
            self.create_archive()

        # Simuler le telechargement de l'archive.
        def fake_download(**kwargs):

            self.create_archive()

            return {
                "archive_path": str(self.archive_path),
                "status": "downloaded",
                "attempts": 1,
            }

        with patch(
            f"{MODULE}.download_archive_with_retry",
            side_effect=fake_download,
        ) as mocked:

            result = process_sequence(
                self.sequence_id,
                self.archive_url,
                self.expected,
                self.output_root,
                self.archive_root,
            )

            self.assertEqual(
                result["action"],
                expected_action,
            )

            self.assertEqual(
                result["processing_status"],
                expected_status,
            )

            expected_calls = int(
                expected_action in {
                    "download_extract",
                    "download_repair",
                }
            )

            self.assertEqual(
                mocked.call_count,
                expected_calls,
            )

        # Verifier le resultat final du traitement.
        if expected_status in {"completed", "skipped"}:

            final = validate_existing_sequence(
                self.sequence_id,
                self.expected,
                self.output_root,
            )

            self.assertEqual(final["status"], "complete")
            self.assertEqual(final["valid_count"], 2)

        elif expected_status == "manual_review":

            self.assertEqual(
                (self.sequence_dir / self.filename2).read_bytes(),
                b"invalid jpeg",
            )

    def test_pipeline_download_extract(self):

        self.run_pipeline_case(
            "missing", False,
            "download_extract", "completed",
        )

    def test_pipeline_extract_existing(self):

        self.run_pipeline_case(
            "missing", True,
            "extract_existing_archive", "completed",
        )

    def test_pipeline_download_repair(self):

        self.run_pipeline_case(
            "partial", False,
            "download_repair", "completed",
        )

    def test_pipeline_repair_existing(self):

        self.run_pipeline_case(
            "partial", True,
            "repair_from_archive", "completed",
        )

    def test_pipeline_skip_complete(self):

        self.run_pipeline_case(
            "complete", False,
            "skip_complete", "skipped",
        )

    def test_pipeline_manual_review(self):

        self.run_pipeline_case(
            "invalid", False,
            "manual_review", "manual_review",
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
