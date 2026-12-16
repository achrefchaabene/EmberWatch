
"""Tests de l'interface graphique d'annotation EmberWatch M4."""

# =========================================================
# 1. Imports
# =========================================================

import tkinter as tk
import unittest

from unittest.mock import patch

# Réutiliser les fixtures du moteur d'annotation.
import test_annotation_session as fixtures

from src.false_alarms.annotation_gui import AnnotationGUI

from src.false_alarms.contract import (
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.roi_extractor import ExtractedROI


# =========================================================
# 2. Infrastructure commune des tests graphiques
# =========================================================

class TestAnnotationGUI(unittest.TestCase):
    """Tester l'interface M4 avec une session contrôlée."""

    def setUp(self):
        """Préparer une session et une fenêtre de test."""

        # Créer les données temporaires avec les fixtures
        # existantes du moteur AnnotationSession.
        fixtures.TestAnnotationSession.setUp(self)

        # Créer une fenêtre Tkinter indépendante.
        try:

            self.root = tk.Tk()

        except tk.TclError as error:

            self.skipTest(
                f"Tkinter display unavailable: {error}"
            )

        # Garantir la fermeture de la fenêtre après chaque test.
        self.addCleanup(self.destroy_test_window)

        # Masquer la fenêtre pendant les tests automatisés.
        self.root.withdraw()

        # Créer une session d'annotation contrôlée.
        self.session = self.create_session()

        # Initialiser l'interface graphique complète.
        self.gui = AnnotationGUI(
            root=self.root,
            session=self.session,
        )

        # Finaliser les opérations graphiques en attente.
        self.root.update_idletasks()

    def create_candidate(self, *args, **kwargs):
        """Réutiliser la création des candidats de test."""

        return fixtures.TestAnnotationSession.create_candidate(
            self,
            *args,
            **kwargs,
        )

    def create_session(self, *args, **kwargs):
        """Réutiliser la création des sessions de test."""

        return fixtures.TestAnnotationSession.create_session(
            self,
            *args,
            **kwargs,
        )

    def destroy_test_window(self):
        """Libérer proprement les ressources Tkinter."""

        try:

            self.root.destroy()

        except tk.TclError:

            # La fenêtre peut avoir été fermée par un test.
            pass

    # =====================================================
    # 3. Tests d'initialisation
    # =====================================================

    def test_gui_initialization(self):
        """Vérifier l'initialisation complète de l'interface."""

        self.assertIs(
            self.gui.session,
            self.session,
        )

        self.assertIs(
            self.gui.root,
            self.root,
        )

        self.assertTrue(
            self.gui.main_frame.winfo_exists()
        )

        self.assertTrue(
            self.gui.metadata_frame.winfo_exists()
        )

        self.assertTrue(
            self.gui.progress_frame.winfo_exists()
        )

        self.assertTrue(
            self.gui.image_frame.winfo_exists()
        )

        self.assertTrue(
            self.gui.annotation_frame.winfo_exists()
        )

        self.assertTrue(
            self.gui.navigation_frame.winfo_exists()
        )

    def test_initial_candidate_position(self):
        """Vérifier la position initiale du candidat."""

        self.assertEqual(
            self.session.current_position,
            1,
        )

        self.assertEqual(
            self.gui.position_var.get(),
            f"Candidate 1 / {self.session.total_candidates}",
        )

    def test_initial_candidate_metadata(self):
        """Vérifier la cohérence des métadonnées affichées."""

        loaded = self.session.current_candidate

        candidate = loaded.candidate

        self.assertEqual(
            self.gui.candidate_id_var.get(),
            loaded.candidate_id,
        )

        self.assertEqual(
            self.gui.sequence_var.get(),
            candidate.sequence_id,
        )

        self.assertEqual(
            self.gui.image_path_var.get(),
            candidate.image_path,
        )

        self.assertEqual(
            self.gui.confidence_var.get(),
            f"{candidate.confidence:.2%}",
        )

        self.assertEqual(
            self.gui.offset_var.get(),
            f"{candidate.relative_seconds:+d} seconds",
        )

        self.assertEqual(
            self.gui.model_var.get(),
            candidate.model_version,
        )

    def test_initial_progress(self):
        """Vérifier les compteurs avant toute annotation."""

        progress = self.session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            0,
        )

        self.assertEqual(
            progress.pending_candidates,
            self.session.total_candidates,
        )

        self.assertEqual(
            self.gui.progress_value_var.get(),
            0.0,
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    # =====================================================
    # 4. Tests des représentations visuelles
    # =====================================================

    def test_three_visual_representations(self):
        """Vérifier la présence des trois images attendues."""

        expected_views = {
            "overview",
            "roi",
            "context",
        }

        self.assertEqual(
            set(self.gui.image_labels),
            expected_views,
        )

        self.assertEqual(
            set(self.gui._photo_images),
            expected_views,
        )

        for key in expected_views:

            with self.subTest(view=key):

                self.assertGreater(
                    self.gui._photo_images[key].width(),
                    0,
                )

                self.assertGreater(
                    self.gui._photo_images[key].height(),
                    0,
                )

               
                # Récupérer la référence graphique du widget.
                widget_image = self.gui.image_labels[key].cget(
                    "image"
                )

                # Normaliser le résultat Tcl/Tk en tuple.
                # Selon la version, Tkinter peut retourner
                # directement un tuple ou une chaîne.
                if isinstance(widget_image, str):

                    widget_image = self.root.tk.splitlist(
                        widget_image
                    )

                # Vérifier que le widget référence exactement
                # l'image attendue, sans référence supplémentaire.
                self.assertEqual(
                    tuple(str(item) for item in widget_image),
                    (str(self.gui._photo_images[key]),),
                )

    def test_displayed_roi_identity(self):
        """Vérifier la conservation de la référence ROI exacte."""

        displayed_roi = self.gui.displayed_roi

        self.assertIsInstance(
            displayed_roi,
            ExtractedROI,
        )

        self.assertEqual(
            displayed_roi.candidate_id,
            self.session.current_candidate.candidate_id,
        )

        # Le moteur doit retourner la même référence en cache.
        self.assertIs(
            displayed_roi,
            self.session.load_current_roi(),
        )

        self.assertIs(
            self.gui.require_displayed_roi(),
            displayed_roi,
        )

    def test_display_image_dimensions(self):
        """Vérifier les limites de taille des images affichées."""

        for key, photo in self.gui._photo_images.items():

            with self.subTest(view=key):

                self.assertLessEqual(
                    photo.width(),
                    380,
                )

                self.assertLessEqual(
                    photo.height(),
                    300,
                )

    def test_clear_displayed_images(self):
        """Vérifier l'invalidation complète des images."""

        # Désactiver la soumission avant le nettoyage.
        self.gui.disable_submission()

        self.gui.clear_displayed_images()

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        for label in self.gui.image_labels.values():

            self.assertFalse(
                label.cget("image")
            )

        # Une annotation sans ROI affichée doit être impossible.
        with self.assertRaises(RuntimeError):

            self.gui.require_displayed_roi()

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

    # =====================================================
    # 5. Tests des catégories et des statuts
    # =====================================================

    def test_all_annotation_categories_available(self):
        """Vérifier la disponibilité des neuf catégories M4."""

        # Récupérer les catégories proposées par les boutons.
        actual_categories = {
            str(button.cget("value"))
            for button in self.gui.category_buttons
        }

        # Récupérer les catégories du contrat métier.
        expected_categories = {
            category.value
            for category in NegativeCategory
        }

        self.assertEqual(
            actual_categories,
            expected_categories,
        )

        self.assertEqual(
            len(self.gui.category_buttons),
            9,
        )

    def test_default_category_is_unknown(self):
        """Vérifier la catégorie initiale prudente."""

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.UNKNOWN.value,
        )

        category, status = (
            self.gui.get_selected_decision()
        )

        self.assertEqual(
            category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            status,
            ReviewStatus.AMBIGUOUS,
        )

    def test_unknown_category_is_ambiguous(self):
        """Vérifier le statut automatique de UNKNOWN."""

        self.gui.category_var.set(
            NegativeCategory.UNKNOWN.value
        )

        self.gui.update_annotation_status()

        category, status = (
            self.gui.get_selected_decision()
        )

        self.assertEqual(
            category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            status,
            ReviewStatus.AMBIGUOUS,
        )

        self.assertEqual(
            self.gui.review_status_var.get(),
            "Review status: AMBIGUOUS",
        )

    def test_known_categories_are_verified(self):
        """Vérifier le statut des huit catégories connues."""

        for category in NegativeCategory:

            if category == NegativeCategory.UNKNOWN:

                continue

            with self.subTest(category=category.value):

                # Simuler la sélection humaine.
                self.gui.category_var.set(
                    category.value
                )

                self.gui.update_annotation_status()

                selected, status = (
                    self.gui.get_selected_decision()
                )

                self.assertEqual(
                    selected,
                    category,
                )

                self.assertEqual(
                    status,
                    ReviewStatus.VERIFIED,
                )

                self.assertEqual(
                    self.gui.review_status_var.get(),
                    "Review status: VERIFIED",
                )

    def test_invalid_category_rejected(self):
        """Refuser une catégorie absente du contrat métier."""

        self.gui.category_var.set(
            "invalid_category"
        )

        with self.assertRaises(ValueError):

            self.gui.get_selected_decision()

        # Vérifier également le message graphique.
        self.gui.update_annotation_status()

        self.assertEqual(
            self.gui.review_status_var.get(),
            "Review status: INVALID",
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Eligibility: invalid decision",
        )

    # =====================================================
    # 6. Tests de validation des notes humaines
    # =====================================================

    def test_empty_annotation_notes_rejected(self):
        """Refuser une annotation sans justification."""

        self.gui.notes_text.delete(
            "1.0",
            tk.END,
        )

        with self.assertRaises(ValueError):

            self.gui.get_annotation_notes()

    def test_whitespace_annotation_notes_rejected(self):
        """Refuser une justification composée d'espaces."""

        self.gui.notes_text.delete(
            "1.0",
            tk.END,
        )

        self.gui.notes_text.insert(
            "1.0",
            "   \n\t   ",
        )

        with self.assertRaises(ValueError):

            self.gui.get_annotation_notes()

    def test_valid_annotation_notes_normalized(self):
        """Vérifier la normalisation des notes humaines."""

        self.gui.notes_text.delete(
            "1.0",
            tk.END,
        )

        self.gui.notes_text.insert(
            "1.0",
            "  Visible cloud formation.  \n",
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            "Visible cloud formation.",
        )

    # =====================================================
    # 7. Tests de réinitialisation du formulaire
    # =====================================================

    def test_reset_annotation_form(self):
        """Vérifier la réinitialisation complète du formulaire."""

        # Simuler une catégorie et une justification.
        self.gui.category_var.set(
            NegativeCategory.CLOUD.value
        )

        self.gui.notes_text.insert(
            "1.0",
            "Temporary annotation.",
        )

        self.gui.update_annotation_status()

        # Réinitialiser le formulaire.
        self.gui.reset_annotation_form()

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.UNKNOWN.value,
        )

        self.assertEqual(
            self.gui.notes_text.get(
                "1.0",
                "end-1c",
            ),
            "",
        )

        self.assertEqual(
            self.gui.review_status_var.get(),
            "Review status: AMBIGUOUS",
        )

        # La réinitialisation ne doit créer aucune annotation.
        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_category_selection_does_not_submit(self):
        """Vérifier que sélectionner une catégorie ne soumet rien."""

        for category in NegativeCategory:

            with self.subTest(category=category.value):

                self.gui.category_var.set(
                    category.value
                )

                self.gui.update_annotation_status()

                # Aucune décision ne doit être enregistrée
                # avant une soumission explicite.
                self.assertEqual(
                    len(self.session.annotation_history),
                    0,
                )

                self.assertIsNone(
                    self.session.current_annotation
                )

                self.assertEqual(
                    self.session.get_progress().reviewed_candidates,
                    0,
                )

    # =====================================================
    # 8. Préparation des décisions humaines de test
    # =====================================================

    def prepare_annotation(
        self,
        category=NegativeCategory.CLOUD,
        notes="Visible cloud formation.",
    ):
        """Préparer une décision sans la soumettre."""

        # Sélectionner la catégorie de test.
        self.gui.category_var.set(category.value)

        # Remplacer les notes précédentes.
        self.gui.notes_text.delete("1.0", tk.END)

        self.gui.notes_text.insert("1.0", notes)

        # Synchroniser le statut graphique.
        self.gui.update_annotation_status()

    # =====================================================
    # 9. Tests de soumission des annotations
    # =====================================================

    def test_submit_button_enabled_after_loading(self):
        """Vérifier l'activation après un chargement valide."""

        self.assertIsNotNone(self.gui.displayed_roi)

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_successful_verified_submission(self):
        """Vérifier une soumission humaine valide."""

        self.prepare_annotation()

        displayed_roi = self.gui.displayed_roi

        result = self.gui.submit_current_annotation(
            displayed_roi
        )

        self.assertTrue(result)

        annotation = self.session.current_annotation

        self.assertIsNotNone(annotation)

        self.assertEqual(
            annotation.category,
            NegativeCategory.CLOUD,
        )

        self.assertEqual(
            annotation.review_status,
            ReviewStatus.VERIFIED,
        )

        self.assertEqual(
            annotation.notes,
            "Visible cloud formation.",
        )

        self.assertEqual(
            annotation.image_sha256,
            displayed_roi.image_sha256,
        )

        self.assertEqual(
            annotation.candidate_id,
            displayed_roi.candidate_id,
        )

        self.assertEqual(
            len(self.session.annotation_history),
            1,
        )

    def test_successful_ambiguous_submission(self):
        """Vérifier la soumission d'une décision incertaine."""

        self.prepare_annotation(
            category=NegativeCategory.UNKNOWN,
            notes="Visual evidence is insufficient.",
        )

        result = self.gui.submit_current_annotation(
            self.gui.displayed_roi
        )

        self.assertTrue(result)

        annotation = self.session.current_annotation

        self.assertEqual(
            annotation.category,
            NegativeCategory.UNKNOWN,
        )

        self.assertEqual(
            annotation.review_status,
            ReviewStatus.AMBIGUOUS,
        )

        self.assertFalse(annotation.is_hard_negative)

        progress = self.session.get_progress()

        self.assertEqual(
            progress.ambiguous_candidates,
            1,
        )

    def test_progress_updated_after_submission(self):
        """Vérifier la synchronisation des compteurs graphiques."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        progress = self.session.get_progress()

        self.assertEqual(
            progress.reviewed_candidates,
            1,
        )

        self.assertEqual(
            progress.verified_candidates,
            1,
        )

        self.assertEqual(
            progress.pending_candidates,
            self.session.total_candidates - 1,
        )

        self.assertAlmostEqual(
            self.gui.progress_value_var.get(),
            progress.completion_percentage,
        )

        self.assertEqual(
            self.gui.review_var.get(),
            "VERIFIED | CLOUD",
        )

    # =====================================================
    # 10. Tests de protection contre les doubles soumissions
    # =====================================================

    def test_submission_consumes_displayed_reference(self):
        """Vérifier la consommation de la référence après succès."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_duplicate_submission_rejected(self):
        """Refuser une seconde soumission de la même ROI."""

        self.prepare_annotation()

        displayed_roi = self.gui.displayed_roi

        self.assertTrue(
            self.gui.submit_current_annotation(
                displayed_roi
            )
        )

        history_before = self.session.annotation_history

        progress_before = self.session.get_progress()

        # Réutiliser volontairement une référence consommée.
        self.assertFalse(
            self.gui.submit_current_annotation(
                displayed_roi
            )
        )

        # Vérifier l'absence de modification métier.
        self.assertEqual(
            self.session.annotation_history,
            history_before,
        )

        self.assertEqual(
            self.session.get_progress(),
            progress_before,
        )

    def test_submission_without_display_rejected(self):
        """Refuser une soumission sans affichage actif."""

        self.prepare_annotation()

        old_roi = self.gui.displayed_roi

        self.gui.disable_submission()

        self.gui.clear_displayed_images()

        self.assertFalse(
            self.gui.submit_current_annotation(old_roi)
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        self.assertIsNone(
            self.session.current_annotation
        )

    # =====================================================
    # 11. Tests des références graphiques obsolètes
    # =====================================================

    def test_stale_reference_after_reload_rejected(self):
        """Refuser une ancienne ROI après rechargement."""

        old_roi = self.gui.displayed_roi

        # Forcer un nouveau chargement du même candidat.
        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        new_roi = self.gui.displayed_roi

        self.assertIsNot(
            old_roi,
            new_roi,
        )

        self.prepare_annotation()

        # Tenter une soumission avec l'ancienne référence.
        self.assertFalse(
            self.gui.submit_current_annotation(old_roi)
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        # Le nouvel affichage doit rester disponible.
        self.assertIs(
            self.gui.displayed_roi,
            new_roi,
        )

        self.assertTrue(
            self.gui.submit_current_annotation(new_roi)
        )

    def test_stale_reference_after_candidate_change(self):
        """Refuser une ROI appartenant au candidat précédent."""

        old_roi = self.gui.displayed_roi

        self.assertTrue(
            self.session.has_next
        )

        # Changer de candidat dans le moteur.
        self.session.next_candidate()

        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        new_roi = self.gui.displayed_roi

        self.assertNotEqual(
            old_roi.candidate_id,
            new_roi.candidate_id,
        )

        self.prepare_annotation()

        self.assertFalse(
            self.gui.submit_current_annotation(old_roi)
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        self.assertIs(
            self.gui.displayed_roi,
            new_roi,
        )

    def test_submit_callback_captures_exact_roi(self):
        """Vérifier la référence transmise par le bouton Submit."""

        self.prepare_annotation()

        displayed_roi = self.gui.displayed_roi

        # Observer la soumission réelle sans remplacer sa logique.
        with patch.object(
            self.session,
            "submit_annotation",
            wraps=self.session.submit_annotation,
        ) as mocked_submit:

            # Déclencher la véritable commande Tkinter.
            self.gui.submit_button.invoke()

            mocked_submit.assert_called_once()

            # Vérifier l'identité exacte de l'objet transmis.
            self.assertIs(
                mocked_submit.call_args.kwargs["displayed_roi"],
                displayed_roi,
            )

        self.assertEqual(
            len(self.session.annotation_history),
            1,
        )

    # =====================================================
    # 12. Tests de validation avant soumission
    # =====================================================

    def test_empty_notes_submission_rejected(self):
        """Refuser une soumission sans justification humaine."""

        self.prepare_annotation(notes="")

        displayed_roi = self.gui.displayed_roi

        self.assertFalse(
            self.gui.submit_current_annotation(displayed_roi)
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        # Une erreur de saisie ne consomme pas la ROI.
        self.assertIs(
            self.gui.displayed_roi,
            displayed_roi,
        )

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_invalid_category_submission_rejected(self):
        """Refuser une catégorie invalide avant soumission."""

        self.prepare_annotation()

        self.gui.category_var.set("invalid_category")

        displayed_roi = self.gui.displayed_roi

        self.assertFalse(
            self.gui.submit_current_annotation(displayed_roi)
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        self.assertIs(
            self.gui.displayed_roi,
            displayed_roi,
        )

    # =====================================================
    # 13. Tests des erreurs de chargement et de soumission
    # =====================================================

    def test_loading_failure_disables_submission(self):
        """Bloquer la soumission après une erreur de chargement."""

        with patch.object(
            self.session,
            "load_current_roi",
            side_effect=ValueError("Simulated loading failure"),
        ):

            self.assertFalse(
                self.gui.load_annotation_candidate()
            )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_partial_visual_failure_invalidates_display(self):
        """Invalider toutes les images si une conversion échoue."""

        original_converter = self.gui.create_photo_image

        # Simuler un échec lors de la deuxième conversion.
        with patch.object(
            self.gui,
            "create_photo_image",
            side_effect=[
                original_converter(
                    self.gui.displayed_roi.overview_png,
                    (380, 300),
                ),
                ValueError("Simulated PNG conversion failure"),
            ],
        ):

            self.assertFalse(
                self.gui.load_annotation_candidate()
            )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

        for label in self.gui.image_labels.values():

            self.assertFalse(label.cget("image"))

    def test_engine_submission_failure_invalidates_display(self):
        """Bloquer la réutilisation après un rejet du moteur."""

        self.prepare_annotation()

        displayed_roi = self.gui.displayed_roi

        with patch.object(
            self.session,
            "submit_annotation",
            side_effect=ValueError("Simulated integrity failure"),
        ):

            self.assertFalse(
                self.gui.submit_current_annotation(
                    displayed_roi
                )
            )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_recovery_after_loading_failure(self):
        """Vérifier la récupération après un échec temporaire."""

        with patch.object(
            self.session,
            "load_current_roi",
            side_effect=ValueError("Temporary loading failure"),
        ):

            self.assertFalse(
                self.gui.load_annotation_candidate()
            )

        # Restaurer le chargement réel.
        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        self.assertIsNotNone(
            self.gui.displayed_roi
        )

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

    # =====================================================
    # 14. Tests de correction et de restauration
    # =====================================================

    def test_annotation_revision_requires_reload(self):
        """Vérifier la correction avec une nouvelle référence ROI."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        first_annotation = self.session.current_annotation

        # Recharger le candidat avant toute correction.
        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        # Vérifier la restauration de la décision précédente.
        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.CLOUD.value,
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            first_annotation.notes,
        )

        # Soumettre une correction humaine.
        self.prepare_annotation(
            category=NegativeCategory.FOG,
            notes="Revised decision after visual inspection.",
        )

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        revised_annotation = self.session.current_annotation

        self.assertEqual(
            revised_annotation.category,
            NegativeCategory.FOG,
        )

        self.assertEqual(
            revised_annotation.previous_annotation_id,
            first_annotation.annotation_id,
        )

        self.assertEqual(
            len(self.session.annotation_history),
            2,
        )

        # Deux décisions historiques, mais un seul candidat examiné.
        self.assertEqual(
            self.session.get_progress().reviewed_candidates,
            1,
        )

    # =====================================================
    # 15. Tests des contrôles de navigation
    # =====================================================

    def test_initial_navigation_controls(self):
        """Vérifier les boutons au premier candidat."""

        self.assertEqual(
            self.session.current_position,
            1,
        )

        # Aucun candidat précédent au démarrage.
        self.assertTrue(
            self.gui.previous_button.instate(["disabled"])
        )

        # Le jeu de test contient plusieurs candidats.
        self.assertTrue(self.session.has_next)

        self.assertFalse(
            self.gui.next_button.instate(["disabled"])
        )

        self.assertFalse(
            self.gui.next_pending_button.instate(["disabled"])
        )

        self.assertFalse(
            self.gui.reload_button.instate(["disabled"])
        )

    def test_next_candidate_navigation(self):
        """Vérifier le déplacement vers le candidat suivant."""

        old_roi = self.gui.displayed_roi

        old_position = self.session.current_position

        self.assertTrue(
            self.gui.navigate_next()
        )

        self.assertEqual(
            self.session.current_position,
            old_position + 1,
        )

        self.assertNotEqual(
            self.gui.displayed_roi.candidate_id,
            old_roi.candidate_id,
        )

        self.assertIs(
            self.gui.displayed_roi,
            self.session.load_current_roi(),
        )

        self.assertEqual(
            self.gui.position_var.get(),
            f"Candidate {self.session.current_position} / "
            f"{self.session.total_candidates}",
        )

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_previous_candidate_navigation(self):
        """Vérifier le retour vers le candidat précédent."""

        initial_candidate_id = (
            self.gui.displayed_roi.candidate_id
        )

        initial_roi = self.gui.displayed_roi

        self.assertTrue(
            self.gui.navigate_next()
        )

        self.assertTrue(
            self.gui.navigate_previous()
        )

        self.assertEqual(
            self.session.current_position,
            1,
        )

        self.assertEqual(
            self.gui.displayed_roi.candidate_id,
            initial_candidate_id,
        )

        # Le retour doit produire une nouvelle référence.
        self.assertIsNot(
            self.gui.displayed_roi,
            initial_roi,
        )

        self.assertTrue(
            self.gui.previous_button.instate(["disabled"])
        )

    def test_previous_boundary_protection(self):
        """Empêcher le déplacement avant le premier candidat."""

        initial_roi = self.gui.displayed_roi

        self.assertFalse(
            self.gui.navigate_previous()
        )

        self.assertEqual(
            self.session.current_position,
            1,
        )

        # Aucun rechargement inutile.
        self.assertIs(
            self.gui.displayed_roi,
            initial_roi,
        )

    def test_next_boundary_protection(self):
        """Empêcher le déplacement après le dernier candidat."""

        # Positionner le moteur sur le dernier candidat.
        self.session.go_to(
            self.session.total_candidates - 1
        )

        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        self.gui.update_navigation_controls()

        last_roi = self.gui.displayed_roi

        self.assertTrue(
            self.gui.next_button.instate(["disabled"])
        )

        self.assertFalse(
            self.gui.navigate_next()
        )

        self.assertEqual(
            self.session.current_position,
            self.session.total_candidates,
        )

        self.assertIs(
            self.gui.displayed_roi,
            last_roi,
        )

    def test_reload_preserves_candidate_position(self):
        """Recharger le candidat sans modifier sa position."""

        old_roi = self.gui.displayed_roi

        old_position = self.session.current_position

        self.assertTrue(
            self.gui.reload_current_candidate()
        )

        self.assertEqual(
            self.session.current_position,
            old_position,
        )

        self.assertEqual(
            self.gui.displayed_roi.candidate_id,
            old_roi.candidate_id,
        )

        # Le rechargement doit renouveler la référence.
        self.assertIsNot(
            self.gui.displayed_roi,
            old_roi,
        )

    def test_navigation_button_invokes_next(self):
        """Vérifier la véritable commande du bouton Next."""

        old_position = self.session.current_position

        self.gui.next_button.invoke()

        self.assertEqual(
            self.session.current_position,
            old_position + 1,
        )

        self.assertIsNotNone(
            self.gui.displayed_roi
        )

    # =====================================================
    # 16. Tests de protection du formulaire non enregistré
    # =====================================================

    def test_initial_form_has_no_unsaved_changes(self):
        """Vérifier l'état initial du formulaire."""

        self.assertFalse(
            self.gui.has_unsaved_form_changes()
        )

    def test_category_change_detected(self):
        """Détecter une modification de catégorie."""

        self.gui.category_var.set(
            NegativeCategory.CLOUD.value
        )

        self.gui.update_annotation_status()

        self.assertTrue(
            self.gui.has_unsaved_form_changes()
        )

    def test_notes_change_detected(self):
        """Détecter une modification des notes."""

        self.gui.notes_text.insert(
            "1.0",
            "Unsaved human observation.",
        )

        self.assertTrue(
            self.gui.has_unsaved_form_changes()
        )

    def test_saved_annotation_has_no_unsaved_changes(self):
        """Vérifier l'état après une soumission acceptée."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        self.assertFalse(
            self.gui.has_unsaved_form_changes()
        )

    def test_navigation_cancel_preserves_form(self):
        """Conserver les données si la navigation est annulée."""

        self.prepare_annotation(
            notes="Unsaved observation.",
        )

        old_roi = self.gui.displayed_roi

        old_position = self.session.current_position

        # Simuler le refus de perdre les modifications.
        with patch.object(
            self.gui,
            "confirm_discard_form_changes",
            return_value=False,
        ) as mocked_confirmation:

            self.assertFalse(
                self.gui.navigate_next()
            )

            mocked_confirmation.assert_called_once()

        self.assertEqual(
            self.session.current_position,
            old_position,
        )

        self.assertIs(
            self.gui.displayed_roi,
            old_roi,
        )

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.CLOUD.value,
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            "Unsaved observation.",
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_navigation_confirm_discards_unsaved_form(self):
        """Abandonner les modifications après confirmation."""

        self.prepare_annotation(
            notes="Temporary unsaved observation.",
        )

        old_position = self.session.current_position

        # Simuler une confirmation explicite.
        with patch.object(
            self.gui,
            "confirm_discard_form_changes",
            return_value=True,
        ):

            self.assertTrue(
                self.gui.navigate_next()
            )

        self.assertEqual(
            self.session.current_position,
            old_position + 1,
        )

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.UNKNOWN.value,
        )

        self.assertEqual(
            self.gui.notes_text.get("1.0", "end-1c"),
            "",
        )

        # Abandonner le formulaire ne crée aucune annotation.
        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_clean_form_requires_no_confirmation_dialog(self):
        """Éviter une confirmation inutile si rien n'a changé."""

        with patch(
            "tkinter.messagebox.askyesno"
        ) as mocked_dialog:

            self.assertTrue(
                self.gui.confirm_discard_form_changes()
            )

            mocked_dialog.assert_not_called()

    def test_dirty_form_confirmation_dialog(self):
        """Vérifier la demande réelle de confirmation."""

        self.prepare_annotation()

        for answer in (True, False):

            with self.subTest(answer=answer):

                with patch(
                    "tkinter.messagebox.askyesno",
                    return_value=answer,
                ) as mocked_dialog:

                    self.assertEqual(
                        self.gui.confirm_discard_form_changes(),
                        answer,
                    )

                    mocked_dialog.assert_called_once()

                    # Vérifier que le choix par défaut protège
                    # les modifications non soumises.
                    self.assertEqual(
                        mocked_dialog.call_args.kwargs["default"],
                        "no",
                    )


    # =====================================================
    # 17. Tests de navigation vers les candidats en attente
    # =====================================================

    def test_next_pending_skips_reviewed_candidate(self):
        """Naviguer vers un candidat non encore examiné."""

        reviewed_candidate_id = (
            self.gui.displayed_roi.candidate_id
        )

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        self.assertTrue(
            self.gui.navigate_next_pending()
        )

        self.assertNotEqual(
            self.gui.displayed_roi.candidate_id,
            reviewed_candidate_id,
        )

        self.assertIsNone(
            self.session.current_annotation
        )

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_next_pending_disabled_when_complete(self):
        """Désactiver la navigation pending après revue complète."""

        # Examiner tous les candidats du jeu de test.
        for index in range(self.session.total_candidates):

            self.session.go_to(index)

            self.assertTrue(
                self.gui.load_annotation_candidate()
            )

            self.prepare_annotation()

            self.assertTrue(
                self.gui.submit_current_annotation(
                    self.gui.displayed_roi
                )
            )

        progress = self.session.get_progress()

        self.assertTrue(progress.is_complete)

        self.assertEqual(
            progress.pending_candidates,
            0,
        )

        self.assertTrue(
            self.gui.next_pending_button.instate(["disabled"])
        )

        self.assertFalse(
            self.gui.navigate_next_pending()
        )

    # =====================================================
    # 18. Tests des erreurs pendant la navigation
    # =====================================================

    def test_navigation_loading_failure_is_safe(self):
        """Bloquer la soumission si le candidat suivant échoue."""

        old_position = self.session.current_position

        with patch.object(
            self.session,
            "load_current_roi",
            side_effect=ValueError(
                "Simulated navigation loading failure"
            ),
        ):

            self.assertFalse(
                self.gui.navigate_next()
            )

        self.assertEqual(
            self.session.current_position,
            old_position + 1,
        )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

        # Le rechargement reste disponible pour récupérer.
        self.assertFalse(
            self.gui.reload_button.instate(["disabled"])
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

    def test_navigation_restores_existing_annotation(self):
        """Restaurer une annotation au retour sur un candidat."""

        self.prepare_annotation(
            category=NegativeCategory.DUST,
            notes="Visible dust cloud.",
        )

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        saved_annotation = self.session.current_annotation

        self.assertTrue(
            self.gui.navigate_next()
        )

        self.assertTrue(
            self.gui.navigate_previous()
        )

        self.assertEqual(
            self.session.current_annotation,
            saved_annotation,
        )

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.DUST.value,
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            "Visible dust cloud.",
        )

        self.assertFalse(
            self.gui.has_unsaved_form_changes()
        )

        # La navigation ne doit pas dupliquer l'historique.
        self.assertEqual(
            len(self.session.annotation_history),
            1,
        )

    # =====================================================
    # 19. Tests du gestionnaire de fermeture
    # =====================================================

    def test_close_handler_registered(self):
        """Vérifier l'enregistrement du gestionnaire de fermeture."""

        # Récupérer la commande associée à la fermeture.
        registered_handler = self.root.protocol(
            "WM_DELETE_WINDOW"
        )

        self.assertTrue(registered_handler)

    def test_clean_session_closes_without_confirmation(self):
        """Fermer directement une session sans modification."""

        self.assertFalse(
            self.gui.has_unsaved_form_changes()
        )

        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        # Intercepter la destruction pour inspecter l'état final.
        with patch.object(
            self.root,
            "destroy",
        ) as mocked_destroy:

            with patch(
                "tkinter.messagebox.askyesno"
            ) as mocked_dialog:

                self.gui.on_close()

                mocked_dialog.assert_not_called()

                mocked_destroy.assert_called_once()

        # Vérifier l'invalidation des références graphiques.
        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

        self.assertTrue(
            self.gui.submit_button.instate(["disabled"])
        )

    # =====================================================
    # 20. Protection des modifications non enregistrées
    # =====================================================

    def test_close_dirty_form_cancelled(self):
        """Préserver le formulaire si la fermeture est refusée."""

        self.prepare_annotation(
            notes="Unsaved observation before closing.",
        )

        old_roi = self.gui.displayed_roi

        old_position = self.session.current_position

        with patch(
            "tkinter.messagebox.askyesno",
            return_value=False,
        ) as mocked_dialog:

            with patch.object(
                self.root,
                "destroy",
            ) as mocked_destroy:

                self.gui.on_close()

                mocked_dialog.assert_called_once()

                mocked_destroy.assert_not_called()

        # Vérifier la conservation de la référence active.
        self.assertIs(
            self.gui.displayed_roi,
            old_roi,
        )

        self.assertEqual(
            self.session.current_position,
            old_position,
        )

        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.CLOUD.value,
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            "Unsaved observation before closing.",
        )

        self.assertTrue(
            self.gui.has_unsaved_form_changes()
        )

        self.assertFalse(
            self.gui.submit_button.instate(["disabled"])
        )

    def test_close_dirty_form_confirmed(self):
        """Autoriser la fermeture après confirmation explicite."""

        self.prepare_annotation()

        with patch(
            "tkinter.messagebox.askyesno",
            return_value=True,
        ) as mocked_dialog:

            with patch.object(
                self.root,
                "destroy",
            ) as mocked_destroy:

                self.gui.on_close()

                mocked_dialog.assert_called_once()

                mocked_destroy.assert_called_once()

        # La fermeture ne doit pas soumettre le formulaire.
        self.assertEqual(
            len(self.session.annotation_history),
            0,
        )

        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

    # =====================================================
    # 21. Protection des annotations conservées en mémoire
    # =====================================================

    def test_close_reviewed_session_requires_confirmation(self):
        """Protéger les annotations acceptées mais non persistées."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        # Le formulaire est synchronisé avec le moteur.
        self.assertFalse(
            self.gui.has_unsaved_form_changes()
        )

        self.assertEqual(
            len(self.session.annotation_history),
            1,
        )

        history_before = self.session.annotation_history

        progress_before = self.session.get_progress()

        # La présence d'annotations doit suffire à déclencher
        # une confirmation, même si le formulaire est propre.
        with patch(
            "tkinter.messagebox.askyesno",
            return_value=False,
        ) as mocked_dialog:

            with patch.object(
                self.root,
                "destroy",
            ) as mocked_destroy:

                self.gui.on_close()

                mocked_dialog.assert_called_once()

                mocked_destroy.assert_not_called()

        self.assertEqual(
            self.session.annotation_history,
            history_before,
        )

        self.assertEqual(
            self.session.get_progress(),
            progress_before,
        )

    def test_close_reviewed_session_confirmed(self):
        """Autoriser la fermeture d'une session après confirmation."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        history_before = self.session.annotation_history

        with patch(
            "tkinter.messagebox.askyesno",
            return_value=True,
        ) as mocked_dialog:

            with patch.object(
                self.root,
                "destroy",
            ) as mocked_destroy:

                self.gui.on_close()

                mocked_dialog.assert_called_once()

                mocked_destroy.assert_called_once()

        # Le gestionnaire ne doit pas modifier l'historique
        # avant la destruction effective de l'application.
        self.assertEqual(
            self.session.annotation_history,
            history_before,
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

    def test_close_dirty_and_reviewed_session_cancelled(self):
        """Protéger simultanément l'historique et le formulaire."""

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        self.assertTrue(
            self.gui.load_annotation_candidate()
        )

        # Préparer une correction non encore soumise.
        self.prepare_annotation(
            category=NegativeCategory.FOG,
            notes="Unsaved revised observation.",
        )

        history_before = self.session.annotation_history

        old_roi = self.gui.displayed_roi

        with patch(
            "tkinter.messagebox.askyesno",
            return_value=False,
        ) as mocked_dialog:

            with patch.object(
                self.root,
                "destroy",
            ) as mocked_destroy:

                self.gui.on_close()

                mocked_dialog.assert_called_once()

                mocked_destroy.assert_not_called()

        # Vérifier la conservation de l'historique accepté.
        self.assertEqual(
            self.session.annotation_history,
            history_before,
        )

        self.assertEqual(
            self.session.current_annotation.category,
            NegativeCategory.CLOUD,
        )

        # Vérifier la conservation de la correction non soumise.
        self.assertEqual(
            self.gui.category_var.get(),
            NegativeCategory.FOG.value,
        )

        self.assertEqual(
            self.gui.get_annotation_notes(),
            "Unsaved revised observation.",
        )

        self.assertIs(
            self.gui.displayed_roi,
            old_roi,
        )

    # =====================================================
    # 22. Tests de sécurisation de la fermeture
    # =====================================================

    def test_close_confirmation_defaults_to_no(self):
        """Privilégier la conservation des données par défaut."""

        self.prepare_annotation()

        with patch(
            "tkinter.messagebox.askyesno",
            return_value=False,
        ) as mocked_dialog:

            self.gui.on_close()

            mocked_dialog.assert_called_once()

            # Vérifier que la réponse par défaut est négative.
            self.assertEqual(
                mocked_dialog.call_args.kwargs["default"],
                "no",
            )

    def test_confirmed_close_disables_all_controls(self):
        """Désactiver les interactions avant destruction."""

        with patch.object(
            self.root,
            "destroy",
        ) as mocked_destroy:

            self.gui.on_close()

            mocked_destroy.assert_called_once()

        # Vérifier tous les boutons d'action.
        buttons = (
            self.gui.submit_button,
            self.gui.previous_button,
            self.gui.next_button,
            self.gui.next_pending_button,
            self.gui.reload_button,
        )

        for button in buttons:

            with self.subTest(button=str(button)):

                self.assertTrue(
                    button.instate(["disabled"])
                )

        # Aucune référence graphique ne doit rester active.
        self.assertIsNone(
            self.gui.displayed_roi
        )

        self.assertEqual(
            self.gui._photo_images,
            {},
        )

    def test_confirmed_close_destroys_real_window(self):
        """Vérifier la destruction effective de la fenêtre Tk."""

        self.prepare_annotation()

        # Cette fois, ne pas simuler root.destroy().
        with patch(
            "tkinter.messagebox.askyesno",
            return_value=True,
        ) as mocked_dialog:

            self.gui.on_close()

            mocked_dialog.assert_called_once()

        # Une fenêtre Tk détruite ne permet plus cette requête.
        with self.assertRaises(tk.TclError):

            self.root.winfo_exists()

    # =====================================================
    # 23. Construction des sessions de test d'éligibilité
    # =====================================================

    def configure_eligibility_session(
        self,
        source="synthetic",
        split="train",
    ):
        """Construire une interface pour une provenance donnée."""

        from src.false_alarms.contract import DatasetSplit

        # Réutiliser les fixtures existantes du moteur métier.
        if source == "m2":

            mining_run = (
                fixtures.TestAnnotationSession
                .create_declared_m2_run(self)
            )

        elif source == "synthetic":

            mining_run = self.mining_run

        else:

            raise ValueError("Unsupported prediction source")

        # Créer une session indépendante.
        new_session = self.create_session(
            mining_run=mining_run,
            split=DatasetSplit(split),
        )

        # Libérer les ressources de l'ancienne interface.
        self.gui.disable_submission()

        self.gui.clear_displayed_images()

        for widget in self.root.winfo_children():

            widget.destroy()

        # Construire la nouvelle interface.
        self.session = new_session

        self.gui = AnnotationGUI(
            root=self.root,
            session=self.session,
        )

        self.root.update_idletasks()

    # =====================================================
    # 24. Tests des prédictions synthétiques
    # =====================================================

    def test_synthetic_train_eligibility_warning(self):
        """Afficher l'exclusion des prédictions synthétiques."""

        self.configure_eligibility_session(
            source="synthetic",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.CLOUD,
        )

        self.assertTrue(
            self.session.is_synthetic
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Not eligible for training: synthetic prediction.",
        )

    def test_synthetic_val_eligibility_warning(self):
        """Exclure également les prédictions synthétiques de val."""

        self.configure_eligibility_session(
            source="synthetic",
            split="val",
        )

        self.prepare_annotation(
            category=NegativeCategory.CLOUD,
        )

        self.assertTrue(
            self.session.is_synthetic
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Not eligible for training: synthetic prediction.",
        )

    def test_synthetic_verified_negative_not_counted(self):
        """Ne pas compter un négatif synthétique comme négatif M2."""

        self.configure_eligibility_session(
            source="synthetic",
            split="train",
        )

        self.prepare_annotation()

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        annotation = self.session.current_annotation

        # La décision humaine peut être vérifiée.
        self.assertTrue(annotation.is_verified)

        self.assertTrue(annotation.is_hard_negative)

        # Mais sa provenance reste synthétique.
        self.assertFalse(annotation.is_real_prediction)

        progress = self.session.get_progress()

        self.assertEqual(
            progress.verified_candidates,
            1,
        )

        self.assertEqual(
            progress.verified_hard_negatives,
            0,
        )

        self.assertIn(
            "Verified hard negatives (M2): 0",
            self.gui.progress_details_var.get(),
        )

    # =====================================================
    # 25. Tests des prédictions déclarées M2
    # =====================================================

    def test_m2_train_negative_eligibility(self):
        """Afficher le potentiel hard negative pour M2 train."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.CLOUD,
        )

        self.assertFalse(
            self.session.is_synthetic
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Potential hard negative training candidate.",
        )

    def test_m2_train_all_negative_categories(self):
        """Vérifier les sept catégories négatives connues."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        for category in NegativeCategory:

            # Exclure les positifs et les décisions incertaines.
            if category in (
                NegativeCategory.SMOKE,
                NegativeCategory.UNKNOWN,
            ):

                continue

            with self.subTest(category=category.value):

                self.prepare_annotation(
                    category=category,
                )

                self.assertEqual(
                    self.gui.eligibility_var.get(),
                    "Potential hard negative training candidate.",
                )

    def test_m2_train_smoke_eligibility(self):
        """Distinguer les exemples positifs des hard negatives."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.SMOKE,
            notes="Visible smoke plume.",
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Potential positive training candidate. "
            "Not a hard negative.",
        )

    def test_m2_unknown_not_eligible(self):
        """Exclure les décisions humaines ambiguës."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.UNKNOWN,
            notes="Insufficient visual evidence.",
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Not eligible: ambiguous annotation.",
        )

    # =====================================================
    # 26. Protection de la partition de validation
    # =====================================================

    def test_m2_val_negative_validation_only(self):
        """Réserver les négatifs de val à la validation."""

        self.configure_eligibility_session(
            source="m2",
            split="val",
        )

        self.prepare_annotation(
            category=NegativeCategory.CLOUD,
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Potential validation candidate only. "
            "Excluded from training.",
        )

    def test_m2_val_smoke_validation_only(self):
        """Exclure également les positifs de val du train."""

        self.configure_eligibility_session(
            source="m2",
            split="val",
        )

        self.prepare_annotation(
            category=NegativeCategory.SMOKE,
            notes="Visible smoke plume.",
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Potential validation candidate only. "
            "Excluded from training.",
        )

    def test_m2_val_unknown_not_eligible(self):
        """Exclure une décision ambiguë de la validation."""

        self.configure_eligibility_session(
            source="m2",
            split="val",
        )

        self.prepare_annotation(
            category=NegativeCategory.UNKNOWN,
            notes="Uncertain visual evidence.",
        )

        self.assertEqual(
            self.gui.eligibility_var.get(),
            "Not eligible: ambiguous annotation.",
        )

    # =====================================================
    # 27. Tests des compteurs après soumission
    # =====================================================

    def test_m2_verified_negative_counted(self):
        """Compter un négatif vérifié de provenance déclarée M2."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.CLOUD,
        )

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        annotation = self.session.current_annotation

        self.assertTrue(annotation.is_verified)

        self.assertTrue(annotation.is_hard_negative)

        self.assertTrue(annotation.is_real_prediction)

        progress = self.session.get_progress()

        self.assertEqual(
            progress.verified_hard_negatives,
            1,
        )

        self.assertIn(
            "Verified hard negatives (M2): 1",
            self.gui.progress_details_var.get(),
        )

    def test_m2_verified_smoke_not_counted_as_negative(self):
        """Ne jamais compter la fumée comme hard negative."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.SMOKE,
            notes="Visible smoke plume.",
        )

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        annotation = self.session.current_annotation

        self.assertTrue(annotation.is_verified)

        self.assertFalse(annotation.is_hard_negative)

        self.assertEqual(
            self.session.get_progress().verified_hard_negatives,
            0,
        )

    def test_m2_ambiguous_not_counted_as_negative(self):
        """Ne pas compter les décisions ambiguës comme négatifs."""

        self.configure_eligibility_session(
            source="m2",
            split="train",
        )

        self.prepare_annotation(
            category=NegativeCategory.UNKNOWN,
            notes="Uncertain visual evidence.",
        )

        self.assertTrue(
            self.gui.submit_current_annotation(
                self.gui.displayed_roi
            )
        )

        progress = self.session.get_progress()

        self.assertEqual(
            progress.ambiguous_candidates,
            1,
        )

        self.assertEqual(
            progress.verified_hard_negatives,
            0,
        )
