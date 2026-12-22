"""Tests de validation des annotations XML officielles FIgLib."""

import hashlib
import unittest

from unittest.mock import MagicMock, patch

import pandas as pd

from src.data.figlib.annotation_pipeline import BASE_URL
from src.data.figlib.xml_annotations import (
    parse_annotation_xml,
    validate_csv_xml_consistency,
    MAX_XML_BYTES,
)


SEQUENCE = "20160604_FIRE_rm-n-mobo-c"

FILENAME = "1465065600_+00000.jpg"

XML_URL = (
    BASE_URL
    + f"VOC/{SEQUENCE}/1465065600_%2B00000.jpg.xml"
)

XML_CONTENT = f"""
<annotation>
    <folder>../HPWREN-FIgLib/{SEQUENCE}</folder>
    <filename>{FILENAME}</filename>
    <size>
        <width>2048</width>
        <height>1536</height>
        <depth>3</depth>
    </size>
    <object>
        <name>fire</name>
        <bndbox>
            <xmin>10</xmin>
            <ymin>20</ymin>
            <xmax>100</xmax>
            <ymax>120</ymax>
        </bndbox>
    </object>
</annotation>
"""


class TestXMLAnnotations(unittest.TestCase):

    def setUp(self):
        """Preparer les donnees de reference."""

        self.annotations = pd.DataFrame({
            "sequence_id": [SEQUENCE],
            "filename": [FILENAME],
            "xmin": [10],
            "ymin": [20],
            "xmax": [100],
            "ymax": [120],
            "xml_source_url": [XML_URL],
        })

        self.manifest = pd.DataFrame({
            "sequence_id": [SEQUENCE],
            "filename": [FILENAME],
            "width": [2048],
            "height": [1536],
        })

    def parse(self, content=XML_CONTENT):
        """Executer le parseur avec les identifiants attendus."""

        return parse_annotation_xml(
            content,
            SEQUENCE,
            FILENAME,
        )

    def make_session(self, content=XML_CONTENT, status=200):
        """Simuler une reponse HTTP avec lecture progressive."""

        response = MagicMock()

        response.status_code = status

        response.iter_content.return_value = [
            content.encode("utf-8")
        ]

        response.__enter__.return_value = response

        session = MagicMock()

        session.get.return_value = response

        return session

    def validate(self, session=None, annotations=None, manifest=None):
        """Executer la validation sans attente reseau."""

        return validate_csv_xml_consistency(
            annotations=(
                self.annotations
                if annotations is None
                else annotations
            ),
            session=(
                self.make_session()
                if session is None
                else session
            ),
            manifest=manifest,
            request_delay=0,
        )

    def test_valid_xml(self):
        """Verifier la lecture d'une annotation valide."""

        result = self.parse()

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["xmin"], 10)
        self.assertEqual(result.iloc[0]["xml_width"], 2048)

    def test_official_class_preserved(self):
        """Conserver la classe originale sans conversion."""

        result = self.parse()

        self.assertEqual(
            result.iloc[0]["official_class"],
            "fire",
        )

    def test_invalid_xml(self):
        """Refuser un document XML mal forme."""

        with self.assertRaises(ValueError):
            self.parse("<annotation>")

    def test_invalid_root(self):
        """Refuser une racine XML incorrecte."""

        with self.assertRaises(ValueError):
            self.parse("<document/>")

    def test_forbidden_declaration(self):
        """Refuser les declarations DOCTYPE et ENTITY."""

        content = (
            '<!DOCTYPE annotation [<!ENTITY x "test">]>'
            + XML_CONTENT
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_oversized_xml(self):
        """Refuser un document XML trop volumineux."""

        with self.assertRaises(ValueError):
            self.parse("x" * (MAX_XML_BYTES + 1))

    def test_sequence_mismatch(self):
        """Refuser une sequence differente."""

        content = XML_CONTENT.replace(
            SEQUENCE,
            "20160604_FIRE_other-camera",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_filename_mismatch(self):
        """Refuser un nom d'image different."""

        content = XML_CONTENT.replace(
            FILENAME,
            "1465065660_+00060.jpg",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_invalid_dimensions(self):
        """Refuser les dimensions nulles."""

        content = XML_CONTENT.replace(
            "<width>2048</width>",
            "<width>0</width>",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_invalid_bbox(self):
        """Refuser une boite hors image."""

        content = XML_CONTENT.replace(
            "<xmax>100</xmax>",
            "<xmax>3000</xmax>",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_missing_class(self):
        """Refuser un objet sans classe."""

        content = XML_CONTENT.replace(
            "<name>fire</name>",
            "",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_no_objects(self):
        """Refuser une annotation sans objet."""

        start = XML_CONTENT.index("<object>")
        end = XML_CONTENT.index("</object>") + len("</object>")

        content = XML_CONTENT[:start] + XML_CONTENT[end:]

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_multiple_objects(self):
        """Accepter plusieurs objets distincts."""

        start = XML_CONTENT.index("<object>")
        end = XML_CONTENT.index("</object>") + len("</object>")

        second = XML_CONTENT[start:end].replace(
            "<xmin>10</xmin>",
            "<xmin>30</xmin>",
        )

        content = XML_CONTENT.replace(
            "</annotation>",
            second + "</annotation>",
        )

        result = self.parse(content)

        self.assertEqual(len(result), 2)

    def test_duplicate_objects(self):
        """Refuser les objets strictement identiques."""

        start = XML_CONTENT.index("<object>")
        end = XML_CONTENT.index("</object>") + len("</object>")

        content = XML_CONTENT.replace(
            "</annotation>",
            XML_CONTENT[start:end] + "</annotation>",
        )

        with self.assertRaises(ValueError):
            self.parse(content)

    def test_csv_xml_consistency(self):
        """Verifier la coherence, la provenance et les dimensions."""

        session = self.make_session()

        result = self.validate(
            session=session,
            manifest=self.manifest,
        )

        self.assertEqual(len(result), 1)

        self.assertTrue(
            result["xml_verified"].all()
        )

        self.assertTrue(
            result["local_dimensions_verified"].all()
        )

        self.assertEqual(
            result.iloc[0]["official_class"],
            "fire",
        )

        self.assertEqual(
            result.iloc[0]["xml_sha256"],
            hashlib.sha256(
                XML_CONTENT.encode("utf-8")
            ).hexdigest(),
        )

        session.get.assert_called_once_with(
            XML_URL,
            timeout=60,
            allow_redirects=False,
            stream=True,
        )

    def test_csv_xml_bbox_mismatch(self):
        """Refuser une divergence entre CSV et XML."""

        annotations = self.annotations.copy()

        annotations["xmin"] = 15

        with self.assertRaises(ValueError):
            self.validate(annotations=annotations)

    def test_local_dimension_mismatch(self):
        """Refuser une divergence avec les dimensions locales."""

        manifest = self.manifest.copy()

        manifest["width"] = 1024

        with self.assertRaises(ValueError):
            self.validate(manifest=manifest)

    def test_unavailable_local_image(self):
        """Ne pas declarer une dimension locale non verifiee."""

        result = self.validate()

        self.assertFalse(
            result["local_dimensions_verified"].any()
        )

        self.assertTrue(
            result["xml_verified"].all()
        )

    def test_unexpected_xml_url(self):
        """Refuser une URL externe avant toute requete."""

        annotations = self.annotations.copy()

        annotations["xml_source_url"] = (
            "https://example.com/annotation.xml"
        )

        session = self.make_session()

        with self.assertRaises(ValueError):
            self.validate(
                session=session,
                annotations=annotations,
            )

        session.get.assert_not_called()

    def test_http_redirect_rejected(self):
        """Refuser les redirections HTTP."""

        session = self.make_session(status=302)

        with self.assertRaises(ValueError):
            self.validate(session=session)


if __name__ == "__main__":
    unittest.main()
