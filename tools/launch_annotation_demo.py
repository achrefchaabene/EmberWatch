
"""Lancer la demonstration graphique d'annotation M4."""

import argparse
import sys
import tkinter as tk
from pathlib import Path


# =====================================================
# 1. Configuration du projet
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Permettre l'importation des modules internes.
sys.path.insert(0, str(PROJECT_ROOT))

from src.false_alarms.candidate_loader import load_mining_run
from src.false_alarms.annotation_session import AnnotationSession
from src.false_alarms.annotation_gui import AnnotationGUI
from src.false_alarms.contract import DatasetSplit


# =====================================================
# 2. Configuration des chemins
# =====================================================

MANIFEST_PATH = (
    PROJECT_ROOT
    / "data/processed/figlib/temporal_split_v2"
    / "dataset_manifest_temporal.csv"
)

PREDICTIONS_PATH = (
    PROJECT_ROOT
    / "data/processed/false_alarms"
    / "annotation_demo_predictions.jsonl"
)

RUN_DIR = (
    PROJECT_ROOT
    / "data/processed/false_alarms"
    / "annotation_demo_run"
)

IMAGE_ROOT = PROJECT_ROOT / "data/raw/figlib"

# Isoler les annotations synthetiques des donnees reelles.
DATABASE_PATH = (
    PROJECT_ROOT
    / "data/processed/false_alarms"
    / "annotation_demo.sqlite3"
)

ANNOTATOR_ID = "ghofrane-demo"


# =====================================================
# 3. Arguments de la ligne de commande
# =====================================================

def parse_arguments():
    """Configurer les modes de lancement."""

    parser = argparse.ArgumentParser(
        description="EmberWatch M4 annotation demonstration."
    )

    modes = parser.add_mutually_exclusive_group()

    # Reprendre une session deja enregistree.
    modes.add_argument(
        "--resume",
        metavar="SESSION_ID",
        help="Resume an existing SQLite annotation session.",
    )

    # Conserver la compatibilite avec le mode historique.
    modes.add_argument(
        "--memory-only",
        action="store_true",
        help="Run without persistent storage.",
    )

    return parser.parse_args()


# =====================================================
# 4. Chargement securise du run de demonstration
# =====================================================

def load_demo_session(
    session_id=None,
    memory_only=False,
):
    """Creer ou restaurer une session de demonstration."""

    mining_run = load_mining_run(
        run_dir=RUN_DIR,
        manifest_path=MANIFEST_PATH,
        predictions_path=PREDICTIONS_PATH,
    )

    # Interdire l'utilisation accidentelle de donnees reelles.
    if mining_run.prediction_source != "synthetic":
        raise ValueError(
            "The demonstration requires synthetic predictions."
        )

    # Verifier la disponibilite des candidats TRAIN.
    if not mining_run.train_candidates:
        raise ValueError(
            "No TRAIN candidates available for the demonstration."
        )

    # Interdire les modes contradictoires.
    if session_id is not None and memory_only:
        raise ValueError(
            "Cannot resume a memory-only session."
        )

    # Restaurer une session existante.
    if session_id is not None:

        session = AnnotationSession.restore_from_store(
            session_id=session_id,
            mining_run=mining_run,
            database_path=DATABASE_PATH,
            image_root=IMAGE_ROOT,
        )

        # Verifier les contraintes de la demonstration.
        if (
            not session.is_synthetic
            or session.split != DatasetSplit.TRAIN
            or session.annotator_id != ANNOTATOR_ID
        ):
            raise ValueError(
                "Incompatible demonstration session."
            )

        return session

    # Mode temporaire sans sauvegarde.
    if memory_only:

        return AnnotationSession(
            mining_run=mining_run,
            annotator_id=ANNOTATOR_ID,
            split=DatasetSplit.TRAIN,
            image_root=IMAGE_ROOT,
            context_ratio=0.25,
        )

    # Mode par defaut : nouvelle session persistante.
    return AnnotationSession.create_persistent_session(
        mining_run=mining_run,
        annotator_id=ANNOTATOR_ID,
        database_path=DATABASE_PATH,
        split=DatasetSplit.TRAIN,
        image_root=IMAGE_ROOT,
        context_ratio=0.25,
    )


# =====================================================
# 5. Affichage des informations de stockage
# =====================================================

def print_storage_information(session):
    """Afficher le mode de stockage et la commande de reprise."""

    if session.is_persistent:

        print("Storage mode: SQLite")
        print("Database:", session.database_path)
        print("Session ID:", session.session_id)

        print(
            "Resume command:",
            "python tools/launch_annotation_demo.py",
            "--resume",
            session.session_id,
        )

    else:

        print("Storage mode: Memory only")
        print(
            "WARNING: Annotations are not saved to disk."
        )


# =====================================================
# 6. Lancement de l'interface graphique
# =====================================================

def main():
    """Charger les donnees et demarrer Tkinter."""

    args = parse_arguments()

    print("=== EMBERWATCH M4 ANNOTATION DEMO ===")

    # Valider les donnees avant de creer la fenetre.
    session = load_demo_session(
        session_id=args.resume,
        memory_only=args.memory_only,
    )

    print("Prediction source:", session.prediction_source)
    print("Total candidates:", session.total_candidates)
    print("Annotator:", session.annotator_id)
    print("Partition:", session.split.value)
    print("Image root:", IMAGE_ROOT)

    print("WARNING: Synthetic predictions only.")
    print("WARNING: Not eligible for real model training.")

    # Afficher les informations de persistance.
    print_storage_information(session)

    # Afficher la progression initiale.
    initial_progress = session.get_progress()

    print(
        "Initially reviewed:",
        initial_progress.reviewed_candidates,
    )

    print(
        "Initially pending:",
        initial_progress.pending_candidates,
    )

    # Creer la fenetre principale.
    root = tk.Tk()

    try:

        # Connecter la session a l'interface graphique.
        gui = AnnotationGUI(
            root=root,
            session=session,
        )

        print("ANNOTATION GUI: INITIALIZED")

        # Demarrer la boucle evenementielle.
        root.mainloop()

    finally:

        # Liberer les ressources graphiques.
        try:
            root.destroy()
        except tk.TclError:
            pass

    # Afficher le bilan final.
    progress = session.get_progress()

    print("=== FINAL DEMO SESSION ===")
    print("Total candidates:", progress.total_candidates)
    print("Reviewed:", progress.reviewed_candidates)
    print("Pending:", progress.pending_candidates)
    print("Verified:", progress.verified_candidates)
    print("Ambiguous:", progress.ambiguous_candidates)

    print(
        "Verified hard negatives:",
        progress.verified_hard_negatives,
    )

    # Rappeler la commande de reprise apres fermeture.
    print_storage_information(session)

    print("ANNOTATION DEMO: CLOSED")


if __name__ == "__main__":
    main()
