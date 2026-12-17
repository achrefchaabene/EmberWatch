"""Gestion des sessions d'annotation humaine pour le module M4."""

from dataclasses import dataclass
from pathlib import Path

from src.false_alarms.contract import (
    DatasetSplit,
    NegativeCategory,
    ReviewStatus,
)

from src.false_alarms.annotation_contract import (
    HumanAnnotation,
    create_human_annotation,
    validate_annotation_decision,
    validate_sha256,
    validate_text,
)

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    LoadedMiningRun,
)

from src.false_alarms.roi_extractor import (
    DEFAULT_IMAGE_ROOT,
    DEFAULT_CONTEXT_RATIO,
    ExtractedROI,
    extract_candidate_roi,
    validate_context_ratio,
    validate_loaded_candidate,
)


# =========================================================
# 1. Configuration de la session
# =========================================================

SESSION_VERSION = "1.1"

ALLOWED_SESSION_SPLITS = (
    DatasetSplit.TRAIN,
    DatasetSplit.VAL,
)


# =========================================================
# 2. Statistiques immuables de progression
# =========================================================

@dataclass(frozen=True)
class SessionProgress:
    """Représenter l'état courant d'une session."""

    total_candidates: int
    reviewed_candidates: int
    pending_candidates: int
    verified_candidates: int
    ambiguous_candidates: int
    verified_hard_negatives: int
    current_position: int

    @property
    def completion_percentage(self) -> float:
        """Calculer le pourcentage de candidats examinés."""

        if self.total_candidates == 0:
            return 0.0

        return (
            self.reviewed_candidates
            / self.total_candidates
        ) * 100.0

    @property
    def is_complete(self) -> bool:
        """Indiquer si tous les candidats ont été examinés."""

        return (
            self.total_candidates > 0
            and self.pending_candidates == 0
        )


# =========================================================
# 3. Validation des entrées
# =========================================================

def validate_session_split(
    split: DatasetSplit,
) -> None:
    """Autoriser uniquement les partitions TRAIN et VAL."""

    if not isinstance(split, DatasetSplit):

        raise ValueError(
            "Session split must be a DatasetSplit"
        )

    if split not in ALLOWED_SESSION_SPLITS:

        raise ValueError(
            "Annotation sessions cannot use TEST candidates"
        )


def validate_session_candidates(
    mining_run: LoadedMiningRun,
    split: DatasetSplit,
) -> tuple[LoadedCandidate, ...]:
    """Sélectionner et vérifier les candidats de la session."""

    if not isinstance(
        mining_run,
        LoadedMiningRun,
    ):

        raise TypeError(
            "Expected a LoadedMiningRun"
        )

    validate_session_split(split)

    # Vérifier les empreintes globales du mining run.
    validate_sha256(
        mining_run.mining_report_sha256, "mining_report_sha256"
    )

    validate_sha256(
        mining_run.manifest_sha256, "manifest_sha256"
    )

    validate_sha256(
        mining_run.predictions_sha256, "predictions_sha256"
    )

    if mining_run.prediction_source not in (
        "m2",
        "synthetic",
    ):

        raise ValueError(
            "Unsupported prediction source"
        )

    if split == DatasetSplit.TRAIN:

        candidates = mining_run.train_candidates

    else:

        candidates = mining_run.val_candidates

    if not isinstance(candidates, tuple):

        raise TypeError(
            "Session candidates must be a tuple"
        )

    if not candidates:

        raise ValueError(
            f"No candidates available for {split.value}"
        )

    candidate_ids = set()

    for loaded in candidates:

        # Réutiliser les contrôles stricts du ROI Extractor.
        validate_loaded_candidate(loaded)

        candidate = loaded.candidate

        if candidate.split != split:

            raise ValueError(
                "Candidate belongs to another partition"
            )

        if loaded.candidate_id in candidate_ids:

            raise ValueError(
                "Duplicate candidate identifier"
            )

        if (
            loaded.prediction_source
            != mining_run.prediction_source
        ):

            raise ValueError(
                "Candidate prediction source mismatch"
            )

        if (
            loaded.mining_report_sha256
            != mining_run.mining_report_sha256
        ):

            raise ValueError(
                "Candidate mining report mismatch"
            )

        if (
            loaded.manifest_sha256
            != mining_run.manifest_sha256
        ):

            raise ValueError(
                "Candidate manifest mismatch"
            )

        if (
            loaded.predictions_sha256
            != mining_run.predictions_sha256
        ):

            raise ValueError(
                "Candidate predictions mismatch"
            )

        if (
            candidate.model_version
            != mining_run.model_version
        ):

            raise ValueError(
                "Candidate model version mismatch"
            )

        candidate_ids.add(
            loaded.candidate_id
        )

    # Conserver un ordre déterministe et reproductible.
    return tuple(
        sorted(
            candidates,
            key=lambda item: item.candidate_id,
        )
    )


# =========================================================
# 4. Moteur principal de session
# =========================================================

class AnnotationSession:
    """Gérer une session locale d'annotation en mémoire."""

    def __init__(
        self,
        mining_run: LoadedMiningRun,
        annotator_id: str,
        split: DatasetSplit = DatasetSplit.TRAIN,
        image_root: Path = DEFAULT_IMAGE_ROOT,
        context_ratio: float = DEFAULT_CONTEXT_RATIO,
        *,
        bound_run=None,
    ):

        # Vérifier l'identité déclarée de l'annotateur.
        validate_text(annotator_id, "annotator_id")

        # Valider la configuration avant toute lecture d'image.
        validated_ratio = validate_context_ratio(
            context_ratio
        )

        candidates = validate_session_candidates(
            mining_run=mining_run,
            split=split,
        )

        self._mining_run = mining_run

        self._annotator_id = annotator_id

        self._split = split

        self._image_root = Path(image_root)

        self._context_ratio = validated_ratio

        self._candidates = candidates

        self._current_index = 0

        # Conserver uniquement la ROI du candidat courant.
        self._current_roi = None

        # Dernière décision de chaque candidat.
        self._latest_annotations = {}

        # Historique complet des décisions de la session.
        self._annotation_history = []

        # Configuration optionnelle du stockage SQLite.
        # Par defaut, la session fonctionne en memoire.
        self._stored_session = None
        self._database_path = None


        # Empreinte par chemin d'image, commune à toutes ses ROI.
        self._observed_image_hashes = {}

        # Conserver la liaison de provenance de la session.
        self._bound_run = bound_run

        # Le mode historique reste disponible pour les
        # anciennes interfaces et les tests synthetiques.
        # Le parcours de production devra exiger bound_run.
        if bound_run is not None:

            from src.false_alarms.provenance_binding import (
                BoundMiningRun,
                require_bound_candidate,
            )

            if not isinstance(bound_run, BoundMiningRun):
                raise TypeError("Invalid bound mining run")

            if bound_run.mining_run != mining_run:
                raise ValueError(
                    "Session mining provenance mismatch"
                )

            # Initialiser les hashes AVANT la premiere
            # consultation des images.
            for loaded in candidates:

                binding = require_bound_candidate(
                    bound_run,
                    loaded,
                )

                image_path = loaded.candidate.image_path

                previous_hash = (
                    self._observed_image_hashes.get(
                        image_path
                    )
                )

                if (
                    previous_hash is not None
                    and previous_hash != binding.image_sha256
                ):
                    raise ValueError(
                        "Conflicting reference image hashes"
                    )

                self._observed_image_hashes[image_path] = (
                    binding.image_sha256
                )

        # Index permettant une navigation directe par identifiant.
        self._candidate_index = {
            loaded.candidate_id: index
            for index, loaded in enumerate(candidates)
        }

    # =====================================================
    # 5. Propriétés publiques
    # =====================================================

    @property
    def annotator_id(self) -> str:
        """Retourner l'identifiant déclaré de l'annotateur."""

        return self._annotator_id

    @property
    def split(self) -> DatasetSplit:
        """Retourner la partition active."""

        return self._split

    @property
    def prediction_source(self) -> str:
        """Retourner la provenance des prédictions."""

        return self._mining_run.prediction_source

    @property
    def is_synthetic(self) -> bool:
        """Identifier explicitement une session synthétique."""

        return self.prediction_source == "synthetic"

    @property
    def total_candidates(self) -> int:
        """Retourner le nombre total de candidats."""

        return len(self._candidates)

    @property
    def current_index(self) -> int:
        """Retourner l'index courant, à  partir de zéro."""

        return self._current_index

    @property
    def current_position(self) -> int:
        """Retourner la position affichable, à  partir de un."""

        return self._current_index + 1

    @property
    def current_candidate(self) -> LoadedCandidate:
        """Retourner le candidat actuellement sélectionné."""

        return self._candidates[
            self._current_index
        ]

    @property
    def current_annotation(
        self,
    ) -> HumanAnnotation | None:
        """Retourner la dernière annotation du candidat."""

        return self._latest_annotations.get(
            self.current_candidate.candidate_id
        )

    @property
    def annotation_history(
        self,
    ) -> tuple[HumanAnnotation, ...]:
        """Exposer une copie immuable de l'historique."""

        return tuple(
            self._annotation_history
        )

    @property
    def latest_annotations(
        self,
    ) -> tuple[HumanAnnotation, ...]:
        """Retourner les dernières décisions par candidat."""

        return tuple(
            self._latest_annotations[
                loaded.candidate_id
            ]
            for loaded in self._candidates
            if (
                loaded.candidate_id
                in self._latest_annotations
            )
        )

    @property
    def has_previous(self) -> bool:
        """Indiquer si un candidat précédent existe."""

        return self._current_index > 0

    @property
    def has_next(self) -> bool:
        """Indiquer si un candidat suivant existe."""

        return (
            self._current_index
            < self.total_candidates - 1
        )

    # =====================================================
    # 6. Navigation sécurisée
    # =====================================================

    def go_to(
        self,
        index: int,
    ) -> LoadedCandidate:
        """Sélectionner un candidat par son index."""

        # Refuser également les booléens.
        if type(index) is not int:

            raise ValueError(
                "Candidate index must be an integer"
            )

        if not 0 <= index < self.total_candidates:

            raise IndexError(
                "Candidate index outside session bounds"
            )

        if index != self._current_index:

            self._current_index = index

            # Ne jamais réutiliser la ROI d'un autre candidat.
            self._current_roi = None

        return self.current_candidate

    def go_to_candidate(
        self,
        candidate_id: str,
    ) -> LoadedCandidate:
        """Sélectionner un candidat par son identifiant."""

        if not isinstance(candidate_id, str):

            raise TypeError(
                "Candidate identifier must be a string"
            )

        if candidate_id not in self._candidate_index:

            raise ValueError(
                "Candidate not found in session"
            )

        return self.go_to(
            self._candidate_index[candidate_id]
        )

    def next_candidate(
        self,
    ) -> LoadedCandidate:
        """Passer au candidat suivant sans dépasser la fin."""

        if self.has_next:

            return self.go_to(
                self._current_index + 1
            )

        return self.current_candidate

    def previous_candidate(
        self,
    ) -> LoadedCandidate:
        """Revenir au candidat précédent sans dépasser le début."""

        if self.has_previous:

            return self.go_to(
                self._current_index - 1
            )

        return self.current_candidate

    def next_pending_candidate(
        self,
    ) -> LoadedCandidate | None:
        """Chercher le prochain candidat non examiné."""

        # Recherche circulaire dans toute la session.
        for offset in range(
            1,
            self.total_candidates + 1,
        ):

            index = (
                self._current_index + offset
            ) % self.total_candidates

            loaded = self._candidates[index]

            if (
                loaded.candidate_id
                not in self._latest_annotations
            ):

                return self.go_to(index)

        # Tous les candidats ont déjà  une décision.
        return None

    # =====================================================
    # 7. Chargement des représentations visuelles
    # =====================================================

    def load_current_roi(
        self,
        refresh: bool = False,
    ) -> ExtractedROI:
        """Charger la ROI vérifiée du candidat courant."""

        if type(refresh) is not bool:

            raise ValueError(
                "Refresh must be a boolean"
            )

        loaded = self.current_candidate

        if (
            self._current_roi is not None
            and not refresh
        ):

            return self._current_roi

        # Supprimer une ancienne ROI avant une nouvelle lecture.
        self._current_roi = None

        expected_hash = (
            self._observed_image_hashes.get(
                loaded.candidate.image_path
            )
        )

        result = extract_candidate_roi(
            loaded=loaded,
            image_root=self._image_root,
            context_ratio=self._context_ratio,
            expected_image_sha256=expected_hash,
        )

        # Vérifier l'association avec le candidat actif.
        if result.candidate_id != loaded.candidate_id:

            raise ValueError(
                "Extracted ROI candidate mismatch"
            )

        if result.image_path != loaded.candidate.image_path:

            raise ValueError(
                "Extracted ROI image path mismatch"
            )

        if result.prediction_source != self.prediction_source:

            raise ValueError(
                "Extracted ROI prediction source mismatch"
            )

        if result.split != self._split:

            raise ValueError(
                "Extracted ROI partition mismatch"
            )

        if (
            result.mining_report_sha256
            != loaded.mining_report_sha256
        ):

            raise ValueError(
                "Extracted ROI mining report mismatch"
            )

        if (
            result.manifest_sha256
            != loaded.manifest_sha256
        ):

            raise ValueError(
                "Extracted ROI manifest mismatch"
            )

        if (
            result.predictions_sha256
            != loaded.predictions_sha256
        ):

            raise ValueError(
                "Extracted ROI predictions mismatch"
            )

        validate_sha256(
            result.image_sha256, "image_sha256"
        )

        if (
            expected_hash is not None
            and result.image_sha256 != expected_hash
        ):

            raise ValueError(
                "Image changed during annotation session"
            )

        # Mémoriser l'empreinte de la première consultation.
        self._observed_image_hashes[
            loaded.candidate.image_path
        ] = result.image_sha256

        self._current_roi = result

        return result

    # =====================================================
    # 8. Enregistrement des décisions humaines
    # =====================================================

    def submit_annotation(
        self,
        category: NegativeCategory,
        review_status: ReviewStatus,
        notes: str,
        *,
        displayed_roi: ExtractedROI,
    ) -> HumanAnnotation:
        """Valider et conserver une decision humaine."""

        # Vérifier la cohérence catégorie/statut.
        validate_annotation_decision(
            category,
            review_status,
        )

        validate_text(notes, "notes")

        loaded = self.current_candidate

        # Exiger une consultation préalable du candidat.
        if self._current_roi is None:

            raise RuntimeError(
                "Load the current ROI before annotation"
            )

        if (
            self._current_roi.candidate_id
            != loaded.candidate_id
        ):

            raise RuntimeError(
                "Displayed ROI does not match current candidate"
            )

        # Exiger l'objet exact affiché, pas une ancienne ROI ni une copie.
        if not isinstance(displayed_roi, ExtractedROI):
            raise TypeError("Expected an ExtractedROI")

        if displayed_roi is not self._current_roi:
            raise RuntimeError("Displayed ROI is stale or belongs to another session")

        # Conserver l'empreinte de l'image affichée.
        displayed_hash = (
            self._current_roi.image_sha256
        )

        # Revérifier le fichier physique avant la décision.
        verified_roi = self.load_current_roi(
            refresh=True
        )

        if verified_roi.image_sha256 != displayed_hash:

            raise ValueError(
                "Image changed after visual inspection"
            )

        # Vérifier aussi les représentations et leur provenance.
        # En cas de divergence, invalider la vue et exiger un nouvel affichage.
        if verified_roi != displayed_roi:
            self._current_roi = None
            raise ValueError("ROI changed after visual inspection")

        # Invalider la vue utilisée : toute correction nécessite un nouvel
        # affichage. Cela bloque également une soumission retardée en double.
        self._current_roi = None

        previous_annotation = (
            self.current_annotation
        )

        # Toute décision est créée par le contrat officiel M4.
        annotation = create_human_annotation(
            candidate=loaded.candidate,
            annotator_id=self._annotator_id,
            category=category,
            review_status=review_status,
            notes=notes,
            prediction_source=loaded.prediction_source,
            image_sha256=verified_roi.image_sha256,
            mining_report_sha256=(
                loaded.mining_report_sha256
            ),
            previous_annotation=previous_annotation,
        )

        
        # Sauvegarder d'abord dans SQLite si la
        # persistance est active.
        # En cas d'echec, l'historique et les dernieres
        # decisions restent inchanges.
        self._persist_annotation(annotation)

        # Ne jamais ecraser une ancienne decision.
        self._annotation_history.append(
            annotation
        )


        # Mettre à  jour uniquement la dernière décision.
        self._latest_annotations[
            loaded.candidate_id
        ] = annotation

        return annotation

    # =====================================================
    # 9. Statistiques de progression
    # =====================================================

    def get_progress(
        self,
    ) -> SessionProgress:
        """Calculer les statistiques à  partir des décisions."""

        annotations = self.latest_annotations

        reviewed_count = len(annotations)

        verified_count = sum(
            annotation.review_status
            == ReviewStatus.VERIFIED
            for annotation in annotations
        )

        ambiguous_count = sum(
            annotation.review_status
            == ReviewStatus.AMBIGUOUS
            for annotation in annotations
        )

        # Exclure les décisions synthétiques des véritables
        # hard negatives, même si elles sont vérifiées.
        hard_negative_count = sum(
            annotation.is_hard_negative
            and annotation.is_real_prediction
            for annotation in annotations
        )

        return SessionProgress(
            total_candidates=self.total_candidates,
            reviewed_candidates=reviewed_count,
            pending_candidates=(
                self.total_candidates - reviewed_count
            ),
            verified_candidates=verified_count,
            ambiguous_candidates=ambiguous_count,
            verified_hard_negatives=hard_negative_count,
            current_position=self.current_position,
        )

    # =====================================================
    # Restauration d'une session persistante
    # =====================================================

    @classmethod
    def restore_from_store(
        cls,
        session_id: str,
        mining_run: LoadedMiningRun,
        database_path: str | Path,
        image_root: str | Path = DEFAULT_IMAGE_ROOT,
        *,
        bound_run=None,
    ) -> "AnnotationSession":
        """
        Restaurer une session depuis la base SQLite.

        Toutes les annotations et les images associees
        sont validees avant de retourner la session.
        """

        # Imports locaux pour eviter une dependance
        # circulaire entre annotation_session et annotation_store.
        from src.false_alarms.annotation_store import (
            load_stored_session,
            load_annotation_history,
            validate_stored_conversion_binding,
        )

        from src.false_alarms.roi_extractor import (
            load_verified_image,
        )

        # 1. Charger les metadonnees persistantes.
        stored_session = load_stored_session(
            session_id=session_id,
            database_path=database_path,
        )

        # 2. Charger et valider tout l'historique.
        # Verifier la liaison persistante avant
        # de charger les annotations historiques.
        # Une ancienne session M2 non liee reste
        # conservee, mais ne peut pas reprendre le
        # parcours de production avec une provenance absente.
        if (
            stored_session.prediction_source == "m2"
            and bound_run is None
        ):
            raise ValueError(
                "Persistent M2 restoration requires a bound mining run"
            )

        validate_stored_conversion_binding(
            session=stored_session,
            mining_run=mining_run,
            bound_run=bound_run,
        )

        history = load_annotation_history(
            session=stored_session,
            mining_run=mining_run,
            database_path=database_path,
            bound_run=bound_run,
        )

        # 3. Reconstruire la session avec ses
        # parametres d'origine.
        session = cls(
            mining_run=mining_run,
            annotator_id=stored_session.annotator_id,
            split=stored_session.split,
            image_root=image_root,
            context_ratio=stored_session.context_ratio,
            bound_run=bound_run,
        )

        # Structures temporaires : aucune restauration
        # partielle ne doit etre retournee.
        latest_annotations = {}
        observed_image_hashes = {}

        candidates_by_id = {
            candidate.candidate_id: candidate
            for candidate in session._candidates
        }

        # 4. Verifier les images physiques et
        # reconstruire les dernieres decisions.
        for annotation in history:

            candidate = candidates_by_id[
                annotation.candidate_id
            ]

            image_path = candidate.candidate.image_path

            # Comparer chaque annotation historique
            # a la reference originale de conversion.
            if bound_run is not None:

                reference_hash = (
                    session._observed_image_hashes.get(
                        image_path
                    )
                )

                if (
                    reference_hash is None
                    or annotation.image_sha256 != reference_hash
                ):
                    raise ValueError(
                        "Stored annotation conversion hash mismatch"
                    )

            previous_hash = observed_image_hashes.get(
                image_path
            )

            if previous_hash is None:

                # Recalculer et verifier le SHA-256
                # du fichier physique.
                verified_image = load_verified_image(
                    loaded=candidate,
                    image_root=image_root,
                    expected_image_sha256=(
                        annotation.image_sha256
                    ),
                )

                # Memoriser uniquement une empreinte
                # effectivement verifiee.
                observed_image_hashes[image_path] = (
                    verified_image.image_sha256
                )

            elif previous_hash != annotation.image_sha256:

                # Refuser les incoherences entre
                # annotations partageant une image.
                raise ValueError(
                    "Inconsistent hash for shared image"
                )

            # La derniere revision devient la
            # decision courante du candidat.
            latest_annotations[
                annotation.candidate_id
            ] = annotation

        # 5. Restaurer les structures internes uniquement
        # apres validation complete.
        session._annotation_history = list(history)

        session._latest_annotations = latest_annotations

        # Conserver aussi les references des images
        # qui n'ont pas encore ete consultees.
        session._observed_image_hashes.update(
            observed_image_hashes
        )

        # Ne jamais restaurer un ancien ROI en cache.
        session._current_roi = None

        # 6. Reprendre au premier candidat non traite.
        session._current_index = next(
            (
                index
                for index, candidate in enumerate(
                    session._candidates
                )
                if candidate.candidate_id
                not in latest_annotations
            ),
            0,
        )

        # Reactiver la sauvegarde automatique pour
        # les prochaines decisions de la session restauree.
        session._stored_session = stored_session
        session._database_path = Path(
            database_path
        ).resolve()
        # 7. Retourner la session restauree.
        return session

    # =====================================================
    # Gestion de la persistance SQLite
    # =====================================================

    @property
    def is_persistent(self) -> bool:
        """Indiquer si la sauvegarde SQLite est active."""

        return (
            self._stored_session is not None
            and self._database_path is not None
        )

    @property
    def session_id(self) -> str | None:
        """Retourner l'identifiant de la session persistante."""

        if self._stored_session is None:
            return None

        return self._stored_session.session_id

    @property
    def database_path(self) -> Path | None:
        """Retourner le chemin de la base associee."""

        return self._database_path

    @classmethod
    def create_persistent_session(
        cls,
        mining_run: LoadedMiningRun,
        annotator_id: str,
        database_path: str | Path,
        split: DatasetSplit = DatasetSplit.TRAIN,
        image_root: str | Path = DEFAULT_IMAGE_ROOT,
        context_ratio: float = DEFAULT_CONTEXT_RATIO,
        *,
        bound_run=None,
    ) -> "AnnotationSession":
        """Creer une nouvelle session avec sauvegarde SQLite."""

        # Imports locaux pour eviter les dependances circulaires.
        from src.false_alarms.annotation_store import (
            create_stored_session,
            register_annotation_session,
            initialize_annotation_store,
        )

        # 1. Valider et construire la session applicative.
        # Toute nouvelle session persistante M2
        # doit disposer de sa provenance de conversion.
        if (
            mining_run.prediction_source == "m2"
            and bound_run is None
        ):
            raise ValueError(
                "Persistent M2 session requires a bound mining run"
            )

        session = cls(
            mining_run=mining_run,
            annotator_id=annotator_id,
            split=split,
            image_root=image_root,
            context_ratio=context_ratio,
            bound_run=bound_run,
        )

        # 2. Construire les metadonnees persistantes.
        stored_session = create_stored_session(
            mining_run=mining_run,
            annotator_id=annotator_id,
            split=split,
            context_ratio=session._context_ratio,
            bound_run=bound_run,
        )

        # 3. Initialiser et verifier la base SQLite.
        resolved_path = initialize_annotation_store(
            database_path
        )

        # 4. Enregistrer la nouvelle session.
        register_annotation_session(
            session=stored_session,
            database_path=resolved_path,
            bound_run=bound_run,
        )

        # 5. Activer la persistance apres enregistrement.
        session._stored_session = stored_session
        session._database_path = resolved_path

        return session

    def _persist_annotation(
        self,
        annotation: HumanAnnotation,
    ) -> None:
        """Sauvegarder une annotation avant son acceptation."""

        # Conserver le comportement historique en memoire.
        if not self.is_persistent:
            return

        from src.false_alarms.annotation_store import (
            save_annotation,
        )

        # Toute erreur est propagee a l'appelant.
        # Aucune confirmation ne doit etre produite
        # si la transaction SQLite echoue.
        save_annotation(
            session=self._stored_session,
            annotation=annotation,
            mining_run=self._mining_run,
            database_path=self._database_path,
            bound_run=self._bound_run,
        )
