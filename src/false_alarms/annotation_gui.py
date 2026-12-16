
"""Interface graphique d'annotation humaine pour EmberWatch M4."""

import tkinter as tk

from tkinter import ttk
from io import BytesIO

from PIL import Image, ImageTk

from src.false_alarms.annotation_session import AnnotationSession
from src.false_alarms.roi_extractor import ExtractedROI


# =========================================================
# 1. Configuration graphique
# =========================================================

GUI_VERSION = "1.0"

WINDOW_TITLE = "EmberWatch - M4 Human Annotation"

WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 850

BACKGROUND_COLOR = "#111827"
PANEL_COLOR = "#1F2937"
TEXT_COLOR = "#F9FAFB"
ACCENT_COLOR = "#F97316"
WARNING_COLOR = "#FBBF24"

OVERVIEW_DISPLAY_SIZE = (1000, 340)
ROI_DISPLAY_SIZE = (480, 260)
CONTEXT_DISPLAY_SIZE = (480, 260)


# =========================================================
# 2. Classe principale de l'interface
# =========================================================

class AnnotationGUI:
    """Interface locale connectée au moteur d'annotation M4."""

    def __init__(
        self,
        root: tk.Tk,
        session: AnnotationSession,
    ):
        """Initialiser la fenêtre et la session métier."""

        # Vérifier le type de la session fournie.
        if not isinstance(session, AnnotationSession):
            raise TypeError(
                "session must be an AnnotationSession"
            )

        self.root = root
        self.session = session

        # Conserver uniquement la référence effectivement affichée.
        # Cette référence sera utilisée lors de la soumission.
        self.displayed_roi: ExtractedROI | None = None

        # Conserver les références Tkinter des images.
        # Cela évite leur suppression par le garbage collector.
        self._photo_images = {}

        # Configurer la fenêtre principale.
        self.configure_window()

        # Configurer les styles graphiques.
        self.configure_styles()

        
        # Construire le conteneur principal.
        # Les métadonnées et la progression sont initialisées
        # dans build_main_container().
        self.build_main_container()

        # Construire les panneaux de consultation visuelle.
        self.build_image_panel()

        # Construire la zone des messages et des erreurs.
        self.build_status_panel()

        # Construire le formulaire d'annotation humaine.
        self.build_annotation_panel()

        # Construire le bouton de soumission.
        self.build_submission_panel()

        # Construire les commandes de navigation.
        self.build_navigation_panel()

        # Charger le premier candidat uniquement lorsque
        # tous les composants graphiques sont disponibles.
        self.load_annotation_candidate()

        # Synchroniser les commandes de navigation.
        self.update_navigation_controls()

        # Protéger la fermeture contre la perte des annotations.
        self.register_close_handler()


    def configure_window(self):
        """Configurer les propriétés de la fenêtre principale."""

        self.root.title(WINDOW_TITLE)

        self.root.geometry(
            f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}"
        )

        self.root.minsize(900, 650)

        self.root.configure(
            background=BACKGROUND_COLOR
        )

    def configure_styles(self):
        """Définir les styles visuels des composants Tkinter."""

        self.style = ttk.Style(self.root)

        self.style.theme_use("clam")

        self.style.configure(
            "Ember.TFrame",
            background=BACKGROUND_COLOR,
        )

        self.style.configure(
            "Panel.TFrame",
            background=PANEL_COLOR,
        )

        self.style.configure(
            "Ember.TLabel",
            background=BACKGROUND_COLOR,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 10),
        )

        self.style.configure(
            "Title.Ember.TLabel",
            background=BACKGROUND_COLOR,
            foreground=ACCENT_COLOR,
            font=("Segoe UI", 20, "bold"),
        )

        self.style.configure(
            "Warning.Ember.TLabel",
            background=BACKGROUND_COLOR,
            foreground=WARNING_COLOR,
            font=("Segoe UI", 10, "bold"),
        )

    def build_main_container(self):
        """Créer le conteneur principal de l'application."""

       
        # =================================================
        # Conteneur principal avec défilement vertical
        # =================================================

        # Créer un conteneur externe pour le Canvas
        # et la barre de défilement.
        self.scroll_container = ttk.Frame(
            self.root,
            style="Ember.TFrame",
        )

        self.scroll_container.pack(
            fill=tk.BOTH,
            expand=True,
        )

        # Créer une surface graphique défilable.
        self.main_canvas = tk.Canvas(
            self.scroll_container,
            background=BACKGROUND_COLOR,
            highlightthickness=0,
            borderwidth=0,
        )

        self.main_canvas.pack(
            side=tk.LEFT,
            fill=tk.BOTH,
            expand=True,
        )

        # Ajouter une barre de défilement verticale.
        self.vertical_scrollbar = ttk.Scrollbar(
            self.scroll_container,
            orient=tk.VERTICAL,
            command=self.main_canvas.yview,
        )

        self.vertical_scrollbar.pack(
            side=tk.RIGHT,
            fill=tk.Y,
        )

        # Synchroniser le Canvas et la barre de défilement.
        self.main_canvas.configure(
            yscrollcommand=self.vertical_scrollbar.set,
        )

        # Conserver le conteneur principal utilisé
        # par tous les composants déjà implémentés.
        self.main_frame = ttk.Frame(
            self.main_canvas,
            style="Ember.TFrame",
            padding=16,
        )

        # Insérer le conteneur dans la surface défilable.
        self.canvas_window = self.main_canvas.create_window(
            (0, 0),
            window=self.main_frame,
            anchor=tk.NW,
        )

        # Actualiser la zone de défilement lorsque
        # les dimensions du contenu changent.
        self.main_frame.bind(
            "<Configure>",
            lambda event: self.main_canvas.configure(
                scrollregion=self.main_canvas.bbox("all"),
            ),
        )

        # Adapter la largeur du contenu à celle du Canvas.
        self.main_canvas.bind(
            "<Configure>",
            lambda event: self.main_canvas.itemconfigure(
                self.canvas_window,
                width=event.width,
            ),
        )


        # Préparer la zone du titre.
        self.header_frame = ttk.Frame(
            self.main_frame,
            style="Ember.TFrame",
        )

        self.header_frame.pack(
            fill=tk.X,
            pady=(0, 12),
        )

        self.title_label = ttk.Label(
            self.header_frame,
            text="EmberWatch | M4 Annotation",
            style="Title.Ember.TLabel",
        )

        self.title_label.pack(
            anchor=tk.W,
        )

        # Afficher explicitement la provenance des prédictions.
        source = self.session.prediction_source.upper()

        split = self.session.split.value.upper()

        self.source_label = ttk.Label(
            self.header_frame,
            text=f"Partition: {split} | Source: {source}",
            style="Ember.TLabel",
        )

        self.source_label.pack(
            anchor=tk.W,
            pady=(5, 0),
        )

        # Signaler les prédictions artificielles.
        if self.session.is_synthetic:

            self.synthetic_warning = ttk.Label(
                self.header_frame,
                text=(
                    "SYNTHETIC PREDICTIONS - "
                    "Not eligible for training"
                ),
                style="Warning.Ember.TLabel",
            )

            self.synthetic_warning.pack(
                anchor=tk.W,
                pady=(5, 0),
            )

        # Construire les zones de métadonnées et de progression.
        self.build_metadata_panel()

        self.build_progress_panel()

        # Afficher les informations initiales de la session.
        self.update_metadata()

        self.update_progress()

    # =====================================================
    # 3. Métadonnées du candidat
    # =====================================================

    def build_metadata_panel(self):
        """Construire le panneau d'informations du candidat."""

        self.metadata_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=12,
        )

        self.metadata_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        # Définir un style spécifique aux panneaux.
        self.style.configure(
            "Panel.TLabel",
            background=PANEL_COLOR,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 10),
        )

        self.style.configure(
            "PanelTitle.TLabel",
            background=PANEL_COLOR,
            foreground=ACCENT_COLOR,
            font=("Segoe UI", 11, "bold"),
        )

        # Variables synchronisées avec le candidat courant.
        self.position_var = tk.StringVar(master=self.root)

        self.candidate_id_var = tk.StringVar(master=self.root)

        self.sequence_var = tk.StringVar(master=self.root)

        self.image_path_var = tk.StringVar(master=self.root)

        self.confidence_var = tk.StringVar(master=self.root)

        self.offset_var = tk.StringVar(master=self.root)

        self.model_var = tk.StringVar(master=self.root)

        self.review_var = tk.StringVar(master=self.root)

        # Afficher la position du candidat.
        ttk.Label(
            self.metadata_frame,
            textvariable=self.position_var,
            style="PanelTitle.TLabel",
        ).pack(
            anchor=tk.W,
            pady=(0, 6),
        )

        # Regrouper les informations dans une grille.
        self.metadata_grid = ttk.Frame(
            self.metadata_frame,
            style="Panel.TFrame",
        )

        self.metadata_grid.pack(fill=tk.X)

        self.metadata_grid.columnconfigure(1, weight=1)

        # Définir les champs affichés dans le panneau.
        fields = (
            ("Candidate ID", self.candidate_id_var),
            ("Sequence", self.sequence_var),
            ("Image", self.image_path_var),
            ("Confidence", self.confidence_var),
            ("Temporal offset", self.offset_var),
            ("Model version", self.model_var),
            ("Review status", self.review_var),
        )

        # Construire automatiquement les lignes de métadonnées.
        for row_index, (label, variable) in enumerate(fields):

            ttk.Label(
                self.metadata_grid,
                text=f"{label}:",
                style="Panel.TLabel",
            ).grid(
                row=row_index,
                column=0,
                sticky=tk.NW,
                padx=(0, 12),
                pady=2,
            )

            ttk.Label(
                self.metadata_grid,
                textvariable=variable,
                style="Panel.TLabel",
                wraplength=760,
            ).grid(
                row=row_index,
                column=1,
                sticky=tk.W,
                pady=2,
            )

    def update_metadata(self):
        """Synchroniser les métadonnées avec le moteur M4."""

        loaded = self.session.current_candidate

        candidate = loaded.candidate

        annotation = self.session.current_annotation

        # Afficher la position dans la session.
        self.position_var.set(
            f"Candidate {self.session.current_position}"
            f" / {self.session.total_candidates}"
        )

        # Conserver les identifiants complets pour la traçabilité.
        self.candidate_id_var.set(
            loaded.candidate_id
        )

        self.sequence_var.set(
            candidate.sequence_id
        )

        self.image_path_var.set(
            candidate.image_path
        )

        # Afficher la confiance du détecteur.
        # Cette valeur ne constitue pas une vérité terrain.
        self.confidence_var.set(
            f"{candidate.confidence:.2%}"
        )

        # Afficher l'offset sans déduire une catégorie humaine.
        self.offset_var.set(
            f"{candidate.relative_seconds:+d} seconds"
        )

        self.model_var.set(
            candidate.model_version
        )

        # Afficher uniquement la dernière décision disponible.
        if annotation is None:

            self.review_var.set("PENDING")

        else:

            self.review_var.set(
                f"{annotation.review_status.value.upper()}"
                f" | {annotation.category.value.upper()}"
            )

    # =====================================================
    # 4. Progression de la session
    # =====================================================

    def build_progress_panel(self):
        """Construire le panneau de suivi des annotations."""

        self.progress_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=12,
        )

        self.progress_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        self.progress_text_var = tk.StringVar(
            master=self.root
        )

        self.progress_details_var = tk.StringVar(
            master=self.root
        )

        self.progress_value_var = tk.DoubleVar(
            master=self.root,
            value=0.0,
        )

        # Configurer la barre de progression.
        self.style.configure(
            "Ember.Horizontal.TProgressbar",
            troughcolor=BACKGROUND_COLOR,
            background=ACCENT_COLOR,
            bordercolor=PANEL_COLOR,
            lightcolor=ACCENT_COLOR,
            darkcolor=ACCENT_COLOR,
        )

        ttk.Label(
            self.progress_frame,
            textvariable=self.progress_text_var,
            style="PanelTitle.TLabel",
        ).pack(
            anchor=tk.W,
            pady=(0, 6),
        )

        self.progress_bar = ttk.Progressbar(
            self.progress_frame,
            orient=tk.HORIZONTAL,
            mode="determinate",
            maximum=100.0,
            variable=self.progress_value_var,
            style="Ember.Horizontal.TProgressbar",
        )

        self.progress_bar.pack(
            fill=tk.X,
            pady=(0, 6),
        )

        ttk.Label(
            self.progress_frame,
            textvariable=self.progress_details_var,
            style="Panel.TLabel",
            wraplength=760,
        ).pack(
            anchor=tk.W,
        )

    def update_progress(self):
        """Actualiser les statistiques depuis le moteur métier."""

        # Ne jamais recalculer les compteurs dans l'interface.
        progress = self.session.get_progress()

        percentage = progress.completion_percentage

        self.progress_value_var.set(
            percentage
        )

        self.progress_text_var.set(
            f"Reviewed: {progress.reviewed_candidates}"
            f" / {progress.total_candidates}"
            f" ({percentage:.1f}%)"
        )

        self.progress_details_var.set(
            f"Pending: {progress.pending_candidates}"
            f" | Verified: {progress.verified_candidates}"
            f" | Ambiguous: {progress.ambiguous_candidates}"
            f" | Verified hard negatives (M2): "
            f"{progress.verified_hard_negatives}"
        )

    # =====================================================
    # 5. Construction du panneau des images
    # =====================================================

    def build_image_panel(self):
        """Construire les trois zones de consultation visuelle."""

        self.image_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=10,
        )

        self.image_frame.pack(
            fill=tk.BOTH,
            expand=True,
            pady=(0, 8),
        )

        # Configurer trois colonnes de largeur équivalente.
        for column in range(3):

            self.image_frame.columnconfigure(
                column,
                weight=1,
                uniform="image_columns",
            )

        self.image_frame.rowconfigure(
            0,
            weight=1,
        )

        # Conserver les composants associés aux images.
        self.image_labels = {}

        # Définir les trois représentations disponibles.
        views = (
            ("overview", "Overview - Full image"),
            ("roi", "ROI - Detection"),
            ("context", "Context - Surroundings"),
        )

        for column, (key, title) in enumerate(views):

            panel = ttk.Frame(
                self.image_frame,
                style="Panel.TFrame",
                padding=5,
            )

            panel.grid(
                row=0,
                column=column,
                sticky="nsew",
                padx=4,
            )

            # Ajouter le titre de la représentation.
            ttk.Label(
                panel,
                text=title,
                style="PanelTitle.TLabel",
            ).pack(
                anchor=tk.CENTER,
                pady=(0, 8),
            )

            # Préparer le composant d'affichage.
            label = ttk.Label(
                panel,
                text="No image loaded",
                style="Panel.TLabel",
                anchor=tk.CENTER,
            )

            label.pack(
                fill=tk.BOTH,
                expand=True,
            )

            self.image_labels[key] = label

        # Ajouter une légende pour les rectangles.
        self.image_legend = ttk.Label(
            self.image_frame,
            text=(
                "Red rectangle: detected ROI | "
                "Orange rectangle: extended context"
            ),
            style="Panel.TLabel",
            wraplength=850,
        )

        self.image_legend.grid(
            row=1,
            column=0,
            columnspan=3,
            sticky=tk.W,
            pady=(8, 0),
        )

    # =====================================================
    # 6. Conversion des images PNG pour Tkinter
    # =====================================================

    def create_photo_image(
        self,
        png_content: bytes,
        maximum_size: tuple[int, int],
    ):
        """Convertir un PNG en mémoire en image Tkinter."""

        # Refuser un contenu vide ou de type incorrect.
        if not isinstance(png_content, bytes):

            raise TypeError(
                "PNG content must be bytes"
            )

        if not png_content:

            raise ValueError(
                "PNG content must not be empty"
            )

        # Vérifier les dimensions maximales d'affichage.
        if (
            not isinstance(maximum_size, tuple)
            or len(maximum_size) != 2
            or any(
                type(value) is not int or value <= 0
                for value in maximum_size
            )
        ):

            raise ValueError(
                "Invalid maximum display size"
            )

        # Décoder uniquement le PNG produit par le moteur.
        with BytesIO(png_content) as buffer:

            with Image.open(
                buffer,
                formats=["PNG"],
            ) as image:

                image.load()

                # Travailler sur une copie RGB indépendante.
                with image.convert("RGB") as display_image:

                    # Réduire uniquement la représentation visuelle.
                    # Les proportions originales sont conservées.
                    display_image.thumbnail(
                        maximum_size,
                        Image.Resampling.LANCZOS,
                    )

                    # Créer une image compatible avec Tkinter.
                    return ImageTk.PhotoImage(
                        display_image,
                        master=self.root,
                    )

    # =====================================================
    # 7. Nettoyage des représentations visuelles
    # =====================================================

    def clear_displayed_images(self):
        """Supprimer les images et invalider la référence affichée."""

        # Invalider la référence avant toute opération graphique.
        self.displayed_roi = None

        # Retirer les anciennes images des composants.
        for label in self.image_labels.values():

            label.configure(
                image="",
                text="No image loaded",
            )

        # Libérer les références graphiques précédentes.
        self._photo_images.clear()

    # =====================================================
    # 8. Affichage sécurisé des trois représentations
    # =====================================================

    def display_roi(
        self,
        roi: ExtractedROI,
    ):
        """Afficher les trois représentations d'une même ROI."""

        # Ne jamais conserver une ancienne référence active.
        self.clear_displayed_images()

        # Vérifier le type du résultat fourni.
        if not isinstance(roi, ExtractedROI):

            raise TypeError(
                "roi must be an ExtractedROI"
            )

        # Vérifier l'association au candidat courant.
        current_candidate = self.session.current_candidate

        if roi.candidate_id != current_candidate.candidate_id:

            raise ValueError(
                "ROI does not match the current candidate"
            )

        try:

            # Préparer toutes les images avant leur affichage.
            # Une conversion échouée ne doit pas laisser une
            # référence partiellement affichée disponible.
            photos = {
                "overview": self.create_photo_image(
                    roi.overview_png,
                    (380, 300),
                ),
                "roi": self.create_photo_image(
                    roi.roi_png,
                    (380, 300),
                ),
                "context": self.create_photo_image(
                    roi.context_png,
                    (380, 300),
                ),
            }

            # Associer chaque représentation à son composant.
            for key, photo in photos.items():

                self.image_labels[key].configure(
                    image=photo,
                    text="",
                )

            # Conserver les références nécessaires à Tkinter.
            self._photo_images.update(photos)

            # Conserver exactement l'objet fourni par le moteur.
            # Ne pas créer de copie et ne pas relire la ROI ici.
            self.displayed_roi = roi

        except Exception:

            # En cas d'échec, invalider l'ensemble de l'affichage.
            self.clear_displayed_images()

            raise

    # =====================================================
    # 9. Connexion sécurisée au moteur de session
    # =====================================================

    def build_status_panel(self):
        """Construire la zone des messages de l'application."""

        self.status_var = tk.StringVar(
            master=self.root,
            value="Ready",
        )

        self.status_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=8,
        )

        self.status_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        # Afficher les messages de chargement et les erreurs.
        self.status_label = ttk.Label(
            self.status_frame,
            textvariable=self.status_var,
            style="Panel.TLabel",
            wraplength=850,
        )

        self.status_label.pack(
            anchor=tk.W,
            fill=tk.X,
        )

    def set_status(
        self,
        message: str,
        error: bool = False,
    ):
        """Actualiser le message et son apparence."""

        self.status_var.set(message)

        self.status_label.configure(
            foreground=(
                "#F87171"
                if error
                else TEXT_COLOR
            ),
        )

    def load_and_display_current_candidate(
        self,
        refresh: bool = False,
    ) -> bool:
        """Charger et afficher le candidat actif en toute sécurité."""

        # Vérifier le paramètre avant toute opération.
        if type(refresh) is not bool:

            raise TypeError(
                "refresh must be a boolean"
            )

        # Invalider immédiatement l'ancien affichage.
        self.clear_displayed_images()

        try:

            # Synchroniser les informations du candidat actif.
            self.update_metadata()

            self.update_progress()

            self.set_status(
                "Loading and verifying candidate..."
            )

            # Charger la ROI depuis le moteur métier.
            # Le moteur contrôle la provenance et le SHA-256.
            roi = self.session.load_current_roi(
                refresh=refresh
            )

            # Afficher exactement l'objet retourné.
            self.display_roi(roi)

            self.set_status(
                "Candidate loaded successfully."
            )

            return True

        except Exception as error:

            # Ne conserver aucune ancienne ROI après un échec.
            self.clear_displayed_images()

            self.set_status(
                f"Candidate loading failed: {error}",
                error=True,
            )

            return False

    def require_displayed_roi(self) -> ExtractedROI:
        """Récupérer la référence réellement associée à l'affichage."""

        # Interdire une décision sans représentation disponible.
        if self.displayed_roi is None:

            raise RuntimeError(
                "No ROI is currently displayed"
            )

        current_candidate = self.session.current_candidate

        # Vérifier que l'affichage concerne le candidat actif.
        if (
            self.displayed_roi.candidate_id
            != current_candidate.candidate_id
        ):

            self.clear_displayed_images()

            raise RuntimeError(
                "Displayed ROI does not match current candidate"
            )

        # Vérifier la présence des trois références graphiques.
        expected_views = {
            "overview",
            "roi",
            "context",
        }

        if set(self._photo_images) != expected_views:

            self.clear_displayed_images()

            raise RuntimeError(
                "Visual representations are incomplete"
            )

        # Retourner la référence conservée lors de l'affichage.
        # Ne jamais appeler load_current_roi() à cet endroit.
        # Le moteur vérifiera ensuite son identité exacte.
        return self.displayed_roi

    def initialize_visual_interface(self):
        """Initialiser les composants de consultation visuelle."""

        # Construire les trois panneaux d'images.
        self.build_image_panel()

        # Construire la zone des messages.
        self.build_status_panel()

        # Charger le premier candidat de la session.
        return self.load_and_display_current_candidate()

    # =====================================================
    # 10. Construction des contrôles d'annotation
    # =====================================================

    def build_annotation_panel(self):
        """Construire le formulaire d'annotation humaine."""

        from src.false_alarms.contract import NegativeCategory

        self.annotation_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=12,
        )

        self.annotation_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        # Définir les styles des boutons de sélection.
        self.style.configure(
            "Ember.TRadiobutton",
            background=PANEL_COLOR,
            foreground=TEXT_COLOR,
            font=("Segoe UI", 10),
        )

        self.style.map(
            "Ember.TRadiobutton",
            background=[
                ("active", PANEL_COLOR),
            ],
            foreground=[
                ("active", TEXT_COLOR),
            ],
        )

        # Préparer les variables du formulaire.
        # UNKNOWN est la catégorie initiale prudente.
        self.category_var = tk.StringVar(
            master=self.root,
            value=NegativeCategory.UNKNOWN.value,
        )

        self.review_status_var = tk.StringVar(
            master=self.root,
            value="AMBIGUOUS",
        )

        self.eligibility_var = tk.StringVar(
            master=self.root
        )

        ttk.Label(
            self.annotation_frame,
            text="Human annotation",
            style="PanelTitle.TLabel",
        ).pack(
            anchor=tk.W,
            pady=(0, 8),
        )

        # Construire la grille des catégories.
        self.category_frame = ttk.Frame(
            self.annotation_frame,
            style="Panel.TFrame",
        )

        self.category_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        categories = (
            (NegativeCategory.SMOKE, "Smoke"),
            (NegativeCategory.CLOUD, "Cloud"),
            (NegativeCategory.FOG, "Fog"),
            (NegativeCategory.DUST, "Dust"),
            (NegativeCategory.STEAM, "Steam"),
            (NegativeCategory.GLARE, "Glare"),
            (NegativeCategory.HAZE, "Haze"),
            (
                NegativeCategory.OTHER_NEGATIVE,
                "Other negative",
            ),
            (NegativeCategory.UNKNOWN, "Unknown"),
        )

        self.category_buttons = []

        # Répartir les neuf catégories sur trois colonnes.
        for index, (category, label) in enumerate(categories):

            button = ttk.Radiobutton(
                self.category_frame,
                text=label,
                value=category.value,
                variable=self.category_var,
                command=self.update_annotation_status,
                style="Ember.TRadiobutton",
            )

            button.grid(
                row=index // 3,
                column=index % 3,
                sticky=tk.W,
                padx=8,
                pady=3,
            )

            self.category_buttons.append(button)

        for column in range(3):

            self.category_frame.columnconfigure(
                column,
                weight=1,
            )

        # Afficher le statut calculé automatiquement.
        self.review_status_label = ttk.Label(
            self.annotation_frame,
            textvariable=self.review_status_var,
            style="PanelTitle.TLabel",
        )

        self.review_status_label.pack(
            anchor=tk.W,
            pady=(0, 6),
        )

        # Ajouter la zone de justification humaine.
        ttk.Label(
            self.annotation_frame,
            text="Annotation notes:",
            style="Panel.TLabel",
        ).pack(
            anchor=tk.W,
        )

        self.notes_text = tk.Text(
            self.annotation_frame,
            height=3,
            wrap=tk.WORD,
            background=BACKGROUND_COLOR,
            foreground=TEXT_COLOR,
            insertbackground=TEXT_COLOR,
            font=("Segoe UI", 10),
            relief=tk.FLAT,
            padx=8,
            pady=6,
        )

        self.notes_text.pack(
            fill=tk.X,
            pady=(4, 8),
        )

        # Afficher une indication d'éligibilité potentielle.
        self.eligibility_label = ttk.Label(
            self.annotation_frame,
            textvariable=self.eligibility_var,
            style="Panel.TLabel",
            wraplength=850,
        )

        self.eligibility_label.pack(
            anchor=tk.W,
        )

        # Initialiser les informations du formulaire.
        self.update_annotation_status()

    # =====================================================
    # 11. Validation des catégories et des statuts
    # =====================================================

    def get_selected_decision(self):
        """Construire une décision conforme au contrat M4."""

        from src.false_alarms.contract import (
            NegativeCategory,
            ReviewStatus,
        )

        from src.false_alarms.annotation_contract import (
            validate_annotation_decision,
        )

        # Convertir la valeur graphique en catégorie métier.
        category = NegativeCategory(
            self.category_var.get()
        )

        # UNKNOWN implique obligatoirement AMBIGUOUS.
        if category == NegativeCategory.UNKNOWN:

            review_status = ReviewStatus.AMBIGUOUS

        else:

            review_status = ReviewStatus.VERIFIED

        # Appliquer les règles du contrat métier existant.
        validate_annotation_decision(
            category,
            review_status,
        )

        return category, review_status

    def update_annotation_status(self):
        """Synchroniser le statut et l'éligibilité potentielle."""

        from src.false_alarms.contract import (
            DatasetSplit,
            NegativeCategory,
            ReviewStatus,
        )

        try:

            category, review_status = (
                self.get_selected_decision()
            )

        except (ValueError, TypeError):

            self.review_status_var.set(
                "Review status: INVALID"
            )

            self.eligibility_var.set(
                "Eligibility: invalid decision"
            )

            return

        # Afficher le statut issu du contrat métier.
        self.review_status_var.set(
            f"Review status: {review_status.value.upper()}"
        )

        self.review_status_label.configure(
            foreground=(
                WARNING_COLOR
                if review_status == ReviewStatus.AMBIGUOUS
                else "#4ADE80"
            ),
        )

        # Les prédictions synthétiques sont toujours exclues.
        if self.session.is_synthetic:

            message = (
                "Not eligible for training: "
                "synthetic prediction."
            )

        elif review_status == ReviewStatus.AMBIGUOUS:

            message = (
                "Not eligible: "
                "ambiguous annotation."
            )

        elif self.session.split == DatasetSplit.VAL:

            message = (
                "Potential validation candidate only. "
                "Excluded from training."
            )

        elif category == NegativeCategory.SMOKE:

            message = (
                "Potential positive training candidate. "
                "Not a hard negative."
            )

        else:

            message = (
                "Potential hard negative training candidate."
            )

        # Cette indication ne constitue pas une validation finale.
        self.eligibility_var.set(message)

    # =====================================================
    # 12. Réinitialisation et restauration du formulaire
    # =====================================================

    def reset_annotation_form(self):
        """Réinitialiser le formulaire sans créer de décision."""

        from src.false_alarms.contract import NegativeCategory

        self.category_var.set(
            NegativeCategory.UNKNOWN.value
        )

        self.notes_text.delete(
            "1.0",
            tk.END,
        )

        self.update_annotation_status()

    def restore_current_annotation(self):
        """Restaurer la dernière annotation du candidat actif."""

        # Effacer les données du candidat précédent.
        self.reset_annotation_form()

        annotation = self.session.current_annotation

        # Un candidat non examiné conserve le formulaire initial.
        if annotation is None:

            return

        # Restaurer uniquement la dernière décision enregistrée.
        self.category_var.set(
            annotation.category.value
        )

        self.notes_text.insert(
            "1.0",
            annotation.notes,
        )

        self.update_annotation_status()

    def get_annotation_notes(self) -> str:
        """Récupérer et valider la justification humaine."""

        from src.false_alarms.annotation_contract import (
            validate_text,
        )

        # Supprimer les espaces périphériques du texte saisi.
        notes = self.notes_text.get(
            "1.0",
            "end-1c",
        ).strip()

        # Exiger une justification conforme au contrat.
        validate_text(
            notes,
            "notes",
        )

        return notes

    # =====================================================
    # 13. Construction du bouton de soumission
    # =====================================================

    def build_submission_panel(self):
        """Construire les contrôles de soumission humaine."""

        self.submission_frame = ttk.Frame(
            self.annotation_frame,
            style="Panel.TFrame",
        )

        self.submission_frame.pack(
            fill=tk.X,
            pady=(10, 0),
        )

        # Définir le style du bouton principal.
        self.style.configure(
            "Submit.TButton",
            font=("Segoe UI", 11, "bold"),
            background="#15803D",
            foreground="#FFFFFF",
            padding=8,
        )

        self.style.map(
            "Submit.TButton",
            background=[
                ("disabled", "#374151"),
                ("active", "#166534"),
            ],
            foreground=[
                ("disabled", "#9CA3AF"),
            ],
        )

        # Le bouton reste désactivé avant un affichage valide.
        self.submit_button = ttk.Button(
            self.submission_frame,
            text="Submit annotation",
            style="Submit.TButton",
            state=tk.DISABLED,
        )

        self.submit_button.pack(
            side=tk.RIGHT,
        )

        # Indiquer le mode de conservation des annotations.
        
        # Afficher le mode de conservation actif.
        if self.session.is_persistent:
            persistence_text = (
                "SQLite - Automatic saving enabled\n"
                f"Session: {self.session.session_id}"
            )
        else:
            persistence_text = (
                "Session memory only - Not saved to disk"
            )

        self.persistence_label = ttk.Label(
            self.submission_frame,
            text=persistence_text,
            style="Panel.TLabel",
            wraplength=500,
        )


        self.persistence_label.pack(
            side=tk.LEFT,
        )

    # =====================================================
    # 14. Activation et désactivation de la soumission
    # =====================================================

    def disable_submission(self):
        """Désactiver le bouton et supprimer son ancienne commande."""

        self.submit_button.configure(
            state=tk.DISABLED,
            command="",
        )

    def enable_submission(self):
        """Autoriser une soumission liée à la ROI affichée."""

        # Supprimer toute commande associée à un ancien affichage.
        self.disable_submission()

        # Récupérer exactement la référence affichée.
        displayed_roi = self.require_displayed_roi()

        # Capturer cette référence dans la commande du bouton.
        # Une ancienne commande ne doit jamais récupérer
        # automatiquement la ROI d'un nouveau candidat.
        self.submit_button.configure(
            command=lambda roi=displayed_roi: (
                self.submit_current_annotation(roi)
            ),
            state=tk.NORMAL,
        )

    # =====================================================
    # 15. Soumission sécurisée d'une annotation humaine
    # =====================================================

    def submit_current_annotation(
        self,
        displayed_roi: ExtractedROI,
    ) -> bool:
        """Soumettre une décision liée à l'affichage examiné."""

        # Refuser une commande associée à un ancien affichage.
        if (
            self.displayed_roi is None
            or displayed_roi is not self.displayed_roi
        ):

            self.set_status(
                "Submission rejected: stale visual reference.",
                error=True,
            )

            return False

        # Vérifier les informations saisies par l'annotateur.
        try:

            # Contrôler la référence réellement affichée.
            current_roi = self.require_displayed_roi()

            if displayed_roi is not current_roi:

                raise RuntimeError(
                    "Displayed ROI reference has changed"
                )

            # Construire une décision conforme au contrat.
            category, review_status = (
                self.get_selected_decision()
            )

            # Exiger une justification humaine valide.
            notes = self.get_annotation_notes()

        except (ValueError, TypeError, RuntimeError) as error:

            self.set_status(
                f"Invalid annotation: {error}",
                error=True,
            )

            # Désactiver la soumission si l'affichage est invalide.
            if self.displayed_roi is None:

                self.disable_submission()

            return False

        # Bloquer les soumissions répétées.
        self.disable_submission()

        # Consommer la référence graphique avant la soumission.
        # Une nouvelle décision exigera un nouvel affichage.
        self.displayed_roi = None

        self.set_status(
            "Verifying image and submitting annotation..."
        )

        try:

            # Transmettre l'objet exact capturé lors de l'affichage.
            # Le moteur vérifie son identité et l'intégrité
            # des représentations visuelles avant validation.
            annotation = self.session.submit_annotation(
                category=category,
                review_status=review_status,
                notes=notes,
                displayed_roi=displayed_roi,
            )

        except Exception as error:

            # En cas d'échec, ne jamais réutiliser l'ancienne ROI.
            self.clear_displayed_images()

            self.set_status(
                f"Submission failed: {error}. "
                "Reload the candidate before retrying.",
                error=True,
            )

            return False

        # L'annotation a été acceptée par le moteur métier.
        # Une erreur graphique ultérieure ne doit pas être
        # présentée comme un échec de l'enregistrement.
        
        try:

            # Actualiser les métadonnées du candidat.
            self.update_metadata()

            # Actualiser les statistiques de la session.
            self.update_progress()

            # Synchroniser les boutons de navigation
            # après l'acceptation de l'annotation.
            self.update_navigation_controls()

           
            # Adapter la confirmation au stockage actif.
            # Cette partie est executee uniquement apres
            # une soumission reussie.
            if self.session.is_persistent:
                storage_message = (
                    "Saved successfully to SQLite."
                )
            else:
                storage_message = (
                    "Stored in session memory only."
                )

            self.set_status(
                f"Annotation accepted: "
                f"{annotation.category.value.upper()} | "
                f"{annotation.review_status.value.upper()}. "
                f"{storage_message}"
            )



        except Exception as error:

            self.set_status(
                "Annotation accepted, but interface update "
                f"failed: {error}",
                error=True,
            )

        # La soumission reste désactivée jusqu'au rechargement.
        return True

    # =====================================================
    # 16. Chargement complet du formulaire d'annotation
    # =====================================================

    def load_annotation_candidate(self) -> bool:
        """Préparer un candidat pour une nouvelle décision."""

        # Supprimer toute ancienne commande de soumission.
        self.disable_submission()

        # Invalider les anciennes représentations.
        self.clear_displayed_images()

        try:

            # Restaurer la dernière annotation, si elle existe.
            self.restore_current_annotation()

            # Forcer une nouvelle vérification de l'image.
            loaded = self.load_and_display_current_candidate(
                refresh=True,
            )

            # Interdire la soumission après un échec.
            if not loaded:

                return False

            # Activer le bouton avec la nouvelle référence.
            self.enable_submission()

            return True

        except Exception as error:

            # Invalider toutes les références en cas d'erreur.
            self.disable_submission()

            self.clear_displayed_images()

            self.set_status(
                f"Candidate preparation failed: {error}",
                error=True,
            )

            return False

    # =====================================================
    # 17. Construction des commandes de navigation
    # =====================================================

    def build_navigation_panel(self):
        """Construire les commandes de navigation des candidats."""

        self.navigation_frame = ttk.Frame(
            self.main_frame,
            style="Panel.TFrame",
            padding=10,
        )

        self.navigation_frame.pack(
            fill=tk.X,
            pady=(0, 8),
        )

        # Configurer le style des boutons de navigation.
        self.style.configure(
            "Navigation.TButton",
            font=("Segoe UI", 10, "bold"),
            padding=8,
        )

        # Bouton vers le candidat précédent.
        self.previous_button = ttk.Button(
            self.navigation_frame,
            text="Previous",
            command=self.navigate_previous,
            style="Navigation.TButton",
        )

        self.previous_button.pack(
            side=tk.LEFT,
            padx=4,
        )

        # Bouton vers le candidat suivant.
        self.next_button = ttk.Button(
            self.navigation_frame,
            text="Next",
            command=self.navigate_next,
            style="Navigation.TButton",
        )

        self.next_button.pack(
            side=tk.LEFT,
            padx=4,
        )

        # Accéder au prochain candidat non examiné.
        self.next_pending_button = ttk.Button(
            self.navigation_frame,
            text="Next pending",
            command=self.navigate_next_pending,
            style="Navigation.TButton",
        )

        self.next_pending_button.pack(
            side=tk.LEFT,
            padx=4,
        )

        # Recharger et revérifier le candidat courant.
        self.reload_button = ttk.Button(
            self.navigation_frame,
            text="Reload candidate",
            command=self.reload_current_candidate,
            style="Navigation.TButton",
        )

        self.reload_button.pack(
            side=tk.RIGHT,
            padx=4,
        )

        # Synchroniser les boutons avec la session.
        self.update_navigation_controls()

    # =====================================================
    # 18. Synchronisation des commandes
    # =====================================================

    def update_navigation_controls(self):
        """Actualiser les boutons selon la position courante."""

        # Désactiver Previous au début de la session.
        self.previous_button.configure(
            state=(
                tk.NORMAL
                if self.session.has_previous
                else tk.DISABLED
            ),
        )

        # Désactiver Next à la fin de la session.
        self.next_button.configure(
            state=(
                tk.NORMAL
                if self.session.has_next
                else tk.DISABLED
            ),
        )

        # Consulter les statistiques du moteur métier.
        progress = self.session.get_progress()

        # Désactiver Next pending si tout a été examiné.
        self.next_pending_button.configure(
            state=(
                tk.NORMAL
                if progress.pending_candidates > 0
                else tk.DISABLED
            ),
        )

        # Autoriser le rechargement après un échec.
        self.reload_button.configure(
            state=tk.NORMAL,
        )

    def disable_navigation_controls(self):
        """Bloquer temporairement les commandes de navigation."""

        buttons = (
            self.previous_button,
            self.next_button,
            self.next_pending_button,
            self.reload_button,
        )

        for button in buttons:

            button.configure(
                state=tk.DISABLED,
            )

    # =====================================================
    # 19. Protection des modifications non soumises
    # =====================================================

    def has_unsaved_form_changes(self) -> bool:
        """Détecter une modification non soumise du formulaire."""

        from src.false_alarms.contract import NegativeCategory

        # Lire les valeurs actuelles du formulaire.
        current_category = self.category_var.get()

        current_notes = self.notes_text.get(
            "1.0",
            "end-1c",
        ).strip()

        annotation = self.session.current_annotation

        # Déterminer les valeurs de référence.
        if annotation is None:

            original_category = NegativeCategory.UNKNOWN.value

            original_notes = ""

        else:

            original_category = annotation.category.value

            original_notes = annotation.notes

        # Comparer le formulaire à la dernière décision.
        return (
            current_category != original_category
            or current_notes != original_notes
        )

    def confirm_discard_form_changes(self) -> bool:
        """Demander confirmation avant de perdre une saisie."""

        from tkinter import messagebox

        # Aucune confirmation si le formulaire est inchangé.
        if not self.has_unsaved_form_changes():

            return True

        
        # Ne jamais supprimer silencieusement une saisie.
        return messagebox.askyesno(
            title="Unsaved annotation",
            message=(
                "The current form contains unsubmitted changes.\n\n"
                "Discard these changes and continue?"
            ),
            # Privilégier la conservation des modifications.
            default=messagebox.NO,
            parent=self.root,
        )


    # =====================================================
    # 20. Exécution sécurisée de la navigation
    # =====================================================

    def execute_navigation(
        self,
        action: str,
    ) -> bool:
        """Exécuter une navigation sans réutiliser une ancienne ROI."""

        allowed_actions = {
            "previous",
            "next",
            "next_pending",
            "reload",
        }

        # Refuser les commandes non reconnues.
        if action not in allowed_actions:

            raise ValueError(
                "Unknown navigation action"
            )

        # Vérifier les limites avant de modifier l'affichage.
        if action == "previous" and not self.session.has_previous:

            return False

        if action == "next" and not self.session.has_next:

            return False

        if action == "next_pending":

            progress = self.session.get_progress()

            if progress.pending_candidates == 0:

                self.update_navigation_controls()

                self.set_status(
                    "All candidates have been reviewed."
                )

                return False

        # Protéger les modifications non soumises.
        if not self.confirm_discard_form_changes():

            return False

        # Bloquer les anciennes commandes graphiques.
        self.disable_submission()

        self.disable_navigation_controls()

        try:

            # Invalider l'affichage avant de changer de candidat.
            self.clear_displayed_images()

            # Déléguer la navigation au moteur métier.
            if action == "previous":

                self.session.previous_candidate()

            elif action == "next":

                self.session.next_candidate()

            elif action == "next_pending":

                self.session.next_pending_candidate()

            # Pour reload, conserver le candidat courant.

            # Recharger le formulaire et les images.
            # Une nouvelle référence ROI sera capturée.
            return self.load_annotation_candidate()

        except Exception as error:

            # Interdire toute soumission après une erreur.
            self.disable_submission()

            self.clear_displayed_images()

            self.set_status(
                f"Navigation failed: {error}",
                error=True,
            )

            return False

        finally:

            # Restaurer les commandes selon la position réelle.
            self.update_navigation_controls()

    # =====================================================
    # 21. Commandes associées aux boutons
    # =====================================================

    def navigate_previous(self) -> bool:
        """Afficher le candidat précédent."""

        return self.execute_navigation("previous")

    def navigate_next(self) -> bool:
        """Afficher le candidat suivant."""

        return self.execute_navigation("next")

    def navigate_next_pending(self) -> bool:
        """Afficher le prochain candidat non examiné."""

        return self.execute_navigation("next_pending")

    def reload_current_candidate(self) -> bool:
        """Recharger et revérifier le candidat courant."""

        return self.execute_navigation("reload")

    # =====================================================
    # 22. Protection de la fermeture de l'application
    # =====================================================

    def register_close_handler(self):
        """Associer la fermeture à une procédure sécurisée."""

        self.root.protocol(
            "WM_DELETE_WINDOW",
            self.on_close,
        )

    def on_close(self):
        """Protéger les annotations avant la fermeture."""

        from tkinter import messagebox

        # Vérifier les modifications non soumises.
        has_form_changes = self.has_unsaved_form_changes()

        # Consulter les statistiques de la session.
        progress = self.session.get_progress()

        reviewed_count = progress.reviewed_candidates

        # Compter toutes les décisions, y compris les corrections.
        history_count = len(
            self.session.annotation_history
        )

        # Préparer les avertissements nécessaires.
        warnings = []

        if has_form_changes:

            warnings.append(
                "The current form contains unsubmitted changes."
            )

        
        # Avertir uniquement si les annotations validees
        # sont conservees en memoire sans sauvegarde.
        if history_count > 0 and not self.session.is_persistent:


            warnings.append(
                f"Reviewed candidates: {reviewed_count}\n"
                f"Annotation history entries: {history_count}\n\n"
                "Annotations are stored in memory only.\n"
                "Closing the application will permanently "
                "discard this session's annotations."
            )

        # Demander une confirmation si des données
        # risquent d'être perdues.
        if warnings:

            message = (
                "\n\n".join(warnings)
                + "\n\nClose the application anyway?"
            )

            confirmed = messagebox.askyesno(
                title="Confirm application exit",
                message=message,
                parent=self.root,
                default=messagebox.NO,
            )

            # Conserver la session intacte si l'utilisateur refuse.
            if not confirmed:

                return

        # Désactiver les commandes avant la fermeture.
        self.disable_submission()

        self.disable_navigation_controls()

        # Invalider les références graphiques.
        self.clear_displayed_images()

        # Fermer proprement la fenêtre Tkinter.
        self.root.destroy()
