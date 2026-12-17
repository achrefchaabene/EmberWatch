"""Lanceur securise de l'annotation humaine M4 sur M2."""

import argparse
import sys
from pathlib import Path


# =========================================================
# 1. Configuration du projet
# =========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(PROJECT_ROOT))

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.provenance_binding import (
    load_bound_mining_run,
    load_bound_image,
    require_bound_candidate,
)

from src.false_alarms.annotation_session import (
    AnnotationSession,
)


DEFAULT_REAL_DATABASE = (
    PROJECT_ROOT
    / "data/processed/false_alarms"
    / "annotation_real.sqlite3"
)

DEFAULT_IMAGE_ROOT = (
    PROJECT_ROOT / "data/raw/figlib"
)


# =========================================================
# 2. Validation des empreintes de reference
# =========================================================

def parse_sha256(value):
    """Accepter uniquement une empreinte SHA256 valide."""

    if (
        len(value) != 64
        or any(
            char not in "0123456789abcdef"
            for char in value
        )
    ):
        raise argparse.ArgumentTypeError(
            "Expected a lowercase SHA256 digest."
        )

    return value


# =========================================================
# 3. Arguments de la ligne de commande
# =========================================================

def parse_arguments(argv=None):
    """Configurer les modes d'annotation reelle."""

    parser = argparse.ArgumentParser(
        description=(
            "EmberWatch M4 secure real annotation launcher."
        )
    )

    parser.add_argument(
        "--conversion-dir",
        type=Path,
        required=True,
        help="Verified M2 conversion directory.",
    )

    parser.add_argument(
        "--mining-dir",
        type=Path,
        required=True,
        help="Verified M4 mining directory.",
    )

    parser.add_argument(
        "--conversion-report-sha256",
        type=parse_sha256,
        required=True,
        help="Trusted conversion report SHA256.",
    )

    parser.add_argument(
        "--mining-report-sha256",
        type=parse_sha256,
        required=True,
        help="Trusted mining report SHA256.",
    )

    parser.add_argument(
        "--image-root",
        type=Path,
        default=DEFAULT_IMAGE_ROOT,
    )

    parser.add_argument(
        "--database",
        type=Path,
        default=DEFAULT_REAL_DATABASE,
    )

    parser.add_argument(
        "--split",
        choices=("train", "val"),
        required=True,
    )

    modes = parser.add_mutually_exclusive_group(
        required=True
    )

    modes.add_argument(
        "--annotator",
        help="Create a persistent annotation session.",
    )

    modes.add_argument(
        "--resume",
        metavar="SESSION_ID",
        help="Resume an existing annotation session.",
    )

    modes.add_argument(
        "--validate-only",
        action="store_true",
        help="Validate inputs without GUI or persistence.",
    )

    return parser.parse_args(argv)


# =========================================================
# 4. Isoler la base reelle de la demonstration
# =========================================================

def validate_database_path(database):
    """Interdire l'utilisation de la base de demonstration."""

    path = Path(database).resolve()

    if path.name.lower() == "annotation_demo.sqlite3":

        raise ValueError(
            "The demonstration database is forbidden."
        )

    return path


# =========================================================
# 5. Charger le run et sa provenance
# =========================================================

def prepare_bound_run(args):
    """Verifier les rapports et les candidats selectionnes."""

    bound_run = load_bound_mining_run(
        conversion_dir=args.conversion_dir,
        mining_dir=args.mining_dir,
        expected_conversion_report_sha256=(
            args.conversion_report_sha256
        ),
        expected_mining_report_sha256=(
            args.mining_report_sha256
        ),
    )

    mining_run = bound_run.mining_run

    # Interdire les predictions synthetiques.
    if mining_run.prediction_source != "m2":

        raise ValueError(
            "Actual M2 prediction provenance is required."
        )

    split = DatasetSplit(args.split)

    # Selectionner uniquement TRAIN ou VAL.
    if split == DatasetSplit.TRAIN:

        candidates = mining_run.train_candidates

    elif split == DatasetSplit.VAL:

        candidates = mining_run.val_candidates

    else:

        raise ValueError(
            "Only TRAIN and VAL are permitted."
        )

    if not candidates:

        raise ValueError(
            "No candidates available for the selected split."
        )

    # Verifier l'appartenance de chaque candidat au run.
    for loaded in candidates:

        require_bound_candidate(
            bound_run,
            loaded,
        )

        if loaded.candidate.split != split:

            raise ValueError(
                "Candidate partition mismatch."
            )

    return bound_run, split, candidates


# =========================================================
# 6. Verifier les images physiques
# =========================================================

def validate_candidate_images(
    bound_run,
    candidates,
    image_root,
):
    """Verifier chaque image distincte avant annotation."""

    image_root = Path(image_root)

    if not image_root.is_dir():

        raise ValueError(
            "Image root directory does not exist."
        )

    verified_keys = set()

    for loaded in candidates:

        binding = require_bound_candidate(
            bound_run,
            loaded,
        )

        # Eviter de relire plusieurs fois la meme image
        # lorsqu'elle contient plusieurs detections.
        if binding.key in verified_keys:

            continue

        load_bound_image(
            bound_run=bound_run,
            loaded=loaded,
            image_root=image_root,
        )

        verified_keys.add(binding.key)

    return len(verified_keys)


# =========================================================
# 7. Creer ou restaurer une session persistante
# =========================================================

def open_annotation_session(
    args,
    bound_run,
    split,
):
    """Ouvrir une session avec provenance obligatoire."""

    database = validate_database_path(
        args.database
    )

    mining_run = bound_run.mining_run

    if args.resume is not None:

        # Refuser la creation accidentelle d'une base vide.
        if not database.is_file():

            raise FileNotFoundError(database)

        session = AnnotationSession.restore_from_store(
            session_id=args.resume,
            mining_run=mining_run,
            database_path=database,
            image_root=args.image_root,
            bound_run=bound_run,
        )

    else:

        session = AnnotationSession.create_persistent_session(
            mining_run=mining_run,
            annotator_id=args.annotator,
            database_path=database,
            split=split,
            image_root=args.image_root,
            context_ratio=0.25,
            bound_run=bound_run,
        )

    # Recontroler les contraintes de la session ouverte.
    if session.is_synthetic:

        raise ValueError(
            "Synthetic annotation session is forbidden."
        )

    if not session.is_persistent:

        raise ValueError(
            "Persistent storage is mandatory."
        )

    if session.split != split:

        raise ValueError(
            "Annotation session partition mismatch."
        )

    return session


# =========================================================
# 8. Lancer l'interface graphique
# =========================================================

def launch_gui(session):
    """Afficher la GUI apres validation des entrees."""

    # Importer Tkinter uniquement en mode graphique.
    import tkinter as tk

    from src.false_alarms.annotation_gui import (
        AnnotationGUI,
    )

    root = tk.Tk()

    try:

        gui = AnnotationGUI(
            root=root,
            session=session,
        )

        print(
            "REAL ANNOTATION GUI: INITIALIZED",
            flush=True,
        )

        root.mainloop()

    finally:

        try:
            root.destroy()
        except tk.TclError:
            pass


# =========================================================
# 9. Point d'entree principal
# =========================================================

def main(argv=None):
    """Valider les donnees et executer le mode choisi."""

    args = parse_arguments(argv)

    validate_database_path(args.database)

    print("=== EMBERWATCH M4 REAL ANNOTATION ===")

    # Charger uniquement un run lie aux rapports attendus.
    bound_run, split, candidates = prepare_bound_run(
        args
    )

    # Verifier les images avant toute creation de session.
    verified_images = validate_candidate_images(
        bound_run=bound_run,
        candidates=candidates,
        image_root=args.image_root,
    )

    print("Prediction source: m2")
    print("Partition:", split.value)
    print("Candidates:", len(candidates))
    print("Verified unique images:", verified_images)

    print(
        "Conversion report SHA256:",
        bound_run.conversion_report_sha256,
    )

    print(
        "Mining report SHA256:",
        bound_run.mining_run.mining_report_sha256,
    )

    # Mode lecture seule : aucune base ni GUI ouverte.
    if args.validate_only:

        print("Database opened: NO")
        print("GUI launched: NO")
        print("REAL ANNOTATION PREFLIGHT: PASSED")

        return 0

    # Ouvrir une session persistante uniquement apres
    # validation complete des donnees d'entree.
    session = open_annotation_session(
        args=args,
        bound_run=bound_run,
        split=split,
    )

    print("Session ID:", session.session_id)
    print("Database:", session.database_path)
    print("Annotator:", session.annotator_id)

    launch_gui(session)

    progress = session.get_progress()

    print("=== FINAL REAL ANNOTATION SESSION ===")
    print("Total candidates:", progress.total_candidates)
    print("Reviewed:", progress.reviewed_candidates)
    print("Pending:", progress.pending_candidates)
    print("Verified:", progress.verified_candidates)
    print("Ambiguous:", progress.ambiguous_candidates)
    print(
        "Verified hard negatives:",
        progress.verified_hard_negatives,
    )

    print("Session ID:", session.session_id)
    print("REAL ANNOTATION SESSION: CLOSED")

    return 0


if __name__ == "__main__":

    try:

        sys.exit(main())

    except (ValueError, TypeError, OSError, RuntimeError) as exc:

        print(
            f"REAL ANNOTATION ERROR: {exc}",
            file=sys.stderr,
        )

        sys.exit(1)
