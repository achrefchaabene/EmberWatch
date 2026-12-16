
"""Extraction sécurisée des régions d'intérêt pour M4."""

from __future__ import annotations

import hashlib
import io
import math
import os
import stat
import warnings

from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, UnidentifiedImageError

from src.false_alarms.contract import DatasetSplit

from src.false_alarms.candidate_loader import (
    LoadedCandidate,
    validate_candidate_image_path,
)

from src.false_alarms.candidate_export import (
    generate_candidate_id,
)

from src.false_alarms.annotation_contract import (
    validate_sha256,
    validate_candidate_for_annotation,
)


# =========================================================
# 1. Configuration du module ROI
# =========================================================

ROI_VERSION = "1.0"

# Répertoire des images originales FIgLib.
DEFAULT_IMAGE_ROOT = Path("data/raw/figlib")

# Limiter la taille des fichiers JPEG à 50 Mio.
MAX_IMAGE_BYTES = 50 * 1024 * 1024

# Limiter le nombre de pixels pour éviter une
# consommation excessive de mémoire au décodage.
MAX_IMAGE_PIXELS = 40_000_000

# Ajouter 25 % de contexte de chaque côté de la ROI.
DEFAULT_CONTEXT_RATIO = 0.25

# Limiter la marge de contexte autorisée.
MAX_CONTEXT_RATIO = 2.0

# Formats d'images acceptés.
ALLOWED_IMAGE_FORMATS = frozenset({"JPEG"})

ALLOWED_IMAGE_SUFFIXES = frozenset({
    ".jpg",
    ".jpeg",
})


# =========================================================
# 2. Structures de données
# =========================================================

@dataclass(frozen=True)
class VerifiedImage:
    """Représenter une image originale contrôlée."""

    image_path: str
    image_sha256: str
    width: int
    height: int
    content: bytes


@dataclass(frozen=True)
class ExtractedROI:
    """Conserver les régions extraites et leur provenance."""

    candidate_id: str
    image_path: str
    image_sha256: str
    mining_report_sha256: str
    manifest_sha256: str
    predictions_sha256: str
    prediction_source: str
    split: DatasetSplit

    image_width: int
    image_height: int

    # Coordonnées originales produites par M2.
    original_box: tuple[float, float, float, float]

    # Coordonnées entières utilisées pour le découpage.
    crop_box: tuple[int, int, int, int]

    # Région élargie permettant une meilleure annotation.
    context_box: tuple[int, int, int, int]

    # Images encodées en PNG sans compression destructive.
    roi_png: bytes
    context_png: bytes
    overview_png: bytes

    roi_version: str = ROI_VERSION


# =========================================================
# 3. Validation du candidat chargé
# =========================================================

def validate_loaded_candidate(
    loaded: LoadedCandidate,
) -> None:
    """Vérifier le candidat avant tout accès au disque."""

    if not isinstance(loaded, LoadedCandidate):
        raise ValueError(
            "Expected a LoadedCandidate instance"
        )

    candidate = loaded.candidate

    # Réutiliser le contrat d'annotation M4.
    validate_candidate_for_annotation(candidate)

    # Interdire explicitement les données TEST.
    if candidate.split not in (
        DatasetSplit.TRAIN,
        DatasetSplit.VAL,
    ):
        raise ValueError(
            "Only TRAIN and VAL candidates are allowed"
        )

    # Vérifier que l'identifiant correspond au candidat.
    expected_id = generate_candidate_id(candidate)

    if loaded.candidate_id != expected_id:
        raise ValueError(
            "Loaded candidate ID mismatch"
        )

    # Vérifier les empreintes associées au run.
    for field_name in (
        "mining_report_sha256",
        "manifest_sha256",
        "predictions_sha256",
    ):

        validate_sha256(
            getattr(loaded, field_name),
            field_name,
        )

    # La provenance reste déclarative à ce stade.
    if loaded.prediction_source not in (
        "m2",
        "synthetic",
    ):
        raise ValueError(
            "Invalid prediction source"
        )

    # Vérifier les dimensions déclarées par M1.
    for dimension in (
        loaded.image_width,
        loaded.image_height,
    ):

        if type(dimension) is not int:
            raise ValueError(
                "Image dimensions must be integers"
            )

        if dimension <= 0:
            raise ValueError(
                "Image dimensions must be positive"
            )

    if (
        loaded.image_width * loaded.image_height
        > MAX_IMAGE_PIXELS
    ):
        raise ValueError(
            "Declared image exceeds pixel limit"
        )

    x1, y1, x2, y2 = candidate.box

    # Vérifier la bounding box avant le décodage.
    if (
        x1 < 0
        or y1 < 0
        or x2 > loaded.image_width
        or y2 > loaded.image_height
        or x2 <= x1
        or y2 <= y1
    ):
        raise ValueError(
            "Candidate box outside declared image"
        )

    # Réutiliser les contrôles lexicaux du loader.
    validate_candidate_image_path(
        sequence_id=candidate.sequence_id,
        image_path=candidate.image_path,
    )


# =========================================================
# 4. Détection des liens et points de réanalyse Windows
# =========================================================

def reject_link_or_reparse_point(
    path: Path,
) -> os.stat_result:
    """Refuser les liens symboliques et points de réanalyse."""

    # lstat inspecte l'entrée sans suivre un lien symbolique.
    metadata = path.lstat()

    if stat.S_ISLNK(metadata.st_mode):
        raise ValueError(
            f"Symbolic links are forbidden: {path}"
        )

    # Sous Windows, les jonctions utilisent notamment
    # l'attribut FILE_ATTRIBUTE_REPARSE_POINT.
    attributes = getattr(
        metadata,
        "st_file_attributes",
        0,
    )

    reparse_flag = getattr(
        stat,
        "FILE_ATTRIBUTE_REPARSE_POINT",
        0x0400,
    )

    if attributes & reparse_flag:
        raise ValueError(
            f"Reparse points are forbidden: {path}"
        )

    return metadata


# =========================================================
# 5. Validation du répertoire racine
# =========================================================

def validate_image_root(
    image_root: str | Path,
) -> Path:
    """Vérifier le répertoire autorisé des images."""

    # Construire un chemin absolu sans résoudre les liens.
    root = Path(
        os.path.abspath(
            os.fspath(image_root)
        )
    )

    # Contrôler chaque composant existant du chemin.
    # Cela inclut les répertoires parents de la racine.
    components = [
        *reversed(root.parents),
        root,
    ]

    for component in components:

        metadata = reject_link_or_reparse_point(
            component
        )

        if not stat.S_ISDIR(metadata.st_mode):
            raise ValueError(
                f"Expected a directory: {component}"
            )

    return root.resolve(strict=True)


# =========================================================
# 6. Résolution sécurisée du chemin d'une image
# =========================================================

def resolve_candidate_image(
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
) -> Path:
    """Résoudre une image à l'intérieur du dossier FIgLib."""

    # Vérifier le candidat avant toute opération disque.
    validate_loaded_candidate(loaded)

    root = validate_image_root(image_root)

    candidate = loaded.candidate

    filename = validate_candidate_image_path(
        sequence_id=candidate.sequence_id,
        image_path=candidate.image_path,
    )

    # Construire le chemin uniquement à partir
    # des identifiants déjà validés.
    sequence_dir = root / candidate.sequence_id

    image_path = sequence_dir / filename

    # Vérifier le dossier de la séquence.
    sequence_metadata = reject_link_or_reparse_point(
        sequence_dir
    )

    if not stat.S_ISDIR(
        sequence_metadata.st_mode
    ):
        raise ValueError(
            "Sequence path is not a directory"
        )

    # Vérifier que l'image est un fichier ordinaire.
    image_metadata = reject_link_or_reparse_point(
        image_path
    )

    if not stat.S_ISREG(image_metadata.st_mode):
        raise ValueError(
            "Image path is not a regular file"
        )

    # Refuser les extensions non autorisées.
    if (
        image_path.suffix.lower()
        not in ALLOWED_IMAGE_SUFFIXES
    ):
        raise ValueError(
            "Unsupported image extension"
        )

    # Résoudre le chemin physique après les contrôles.
    resolved = image_path.resolve(strict=True)

    # Vérifier que le fichier reste dans la racine.
    try:

        relative_path = resolved.relative_to(root)

    except ValueError as error:

        raise ValueError(
            "Image path escapes the authorized root"
        ) from error

    # Vérifier la correspondance exacte avec le manifeste.
    if (
        relative_path.as_posix()
        != candidate.image_path
    ):
        raise ValueError(
            "Resolved image path mismatch"
        )

    # Vérifier la taille avant la lecture.
    if image_metadata.st_size <= 0:
        raise ValueError(
            "Empty image file"
        )

    if image_metadata.st_size > MAX_IMAGE_BYTES:
        raise ValueError(
            "Image exceeds maximum file size"
        )

    return resolved

# =========================================================
# 7. Calcul de l'empreinte SHA-256
# =========================================================

def compute_image_sha256(
    content: bytes,
) -> str:
    """Calculer l'empreinte du contenu original de l'image."""

    if not isinstance(content, bytes):
        raise ValueError(
            "Image content must be bytes"
        )

    if not content:
        raise ValueError(
            "Cannot hash empty image content"
        )

    return hashlib.sha256(
        content
    ).hexdigest()


# =========================================================
# 8. Identification d'un fichier physique
# =========================================================

def file_identity(
    metadata: os.stat_result,
) -> tuple[int, int, int, int, int]:
    """Identifier un fichier et détecter ses modifications."""

    return (
        metadata.st_dev,
        metadata.st_ino,
        metadata.st_size,
        metadata.st_mtime_ns,
        # Windows stat() may expose creation time in st_ctime while fstat()
        # exposes change time (Python 3.14). Birth time is consistent across
        # both APIs; inode/device, size, mtime and content hashes remain checked.
        (getattr(metadata, 'st_birthtime_ns', metadata.st_ctime_ns)
         if os.name == 'nt' else metadata.st_ctime_ns),
    )


# =========================================================
# 9. Lecture contrôlée des octets de l'image
# =========================================================

def read_candidate_image_bytes(
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
) -> bytes:
    """Lire une image sans modifier son contenu original."""

    # Résoudre le chemin avec les contrôles du bloc 1.
    image_path = resolve_candidate_image(
        loaded=loaded,
        image_root=image_root,
    )

    # Capturer les métadonnées avant l'ouverture.
    before = reject_link_or_reparse_point(
        image_path
    )

    if not stat.S_ISREG(before.st_mode):
        raise ValueError(
            "Expected a regular image file"
        )

    if not 0 < before.st_size <= MAX_IMAGE_BYTES:
        raise ValueError(
            "Invalid image file size"
        )

    # Utiliser uniquement le mode lecture binaire.
    with image_path.open("rb") as stream:

        # Vérifier le fichier réellement ouvert.
        opened = os.fstat(
            stream.fileno()
        )

        if not stat.S_ISREG(opened.st_mode):
            raise ValueError(
                "Opened image is not a regular file"
            )

        if file_identity(opened) != file_identity(before):
            raise ValueError(
                "Image changed before reading"
            )

        # Limiter la lecture même si le fichier
        # augmente de taille pendant l'opération.
        content = stream.read(
            MAX_IMAGE_BYTES + 1
        )

        after_read = os.fstat(
            stream.fileno()
        )

        if file_identity(opened) != file_identity(after_read):
            raise ValueError(
                "Image changed during reading"
            )

    # Contrôler de nouveau le chemin après la lecture.
    resolved_after = resolve_candidate_image(
        loaded=loaded,
        image_root=image_root,
    )

    if resolved_after != image_path:
        raise ValueError(
            "Image path changed during reading"
        )

    after = reject_link_or_reparse_point(
        resolved_after
    )

    if file_identity(before) != file_identity(after):
        raise ValueError(
            "Image file changed during reading"
        )

    # Vérifier la quantité réelle de données lues.
    if not content:
        raise ValueError(
            "Empty image content"
        )

    if len(content) > MAX_IMAGE_BYTES:
        raise ValueError(
            "Image content exceeds maximum size"
        )

    if len(content) != before.st_size:
        raise ValueError(
            "Image content size mismatch"
        )

    return content


# =========================================================
# 10. Validation des propriétés JPEG
# =========================================================

def validate_jpeg_properties(
    image: Image.Image,
    expected_width: int,
    expected_height: int,
) -> None:
    """Vérifier le format et les dimensions de l'image."""

    # Ne pas faire confiance à l'extension du fichier.
    if image.format not in ALLOWED_IMAGE_FORMATS:
        raise ValueError(
            f"Unsupported image format: {image.format}"
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError(
            "Invalid decoded image dimensions"
        )

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            "Decoded image exceeds pixel limit"
        )

    # Comparer les dimensions physiques aux métadonnées M1.
    if (
        width != expected_width
        or height != expected_height
    ):
        raise ValueError(
            "Image dimensions mismatch: "
            f"expected {expected_width}x{expected_height}, "
            f"received {width}x{height}"
        )

    # Les images FIgLib doivent être des images fixes.
    if getattr(image, "n_frames", 1) != 1:
        raise ValueError(
            "Multi-frame images are forbidden"
        )

    # Ne pas appliquer automatiquement une rotation EXIF.
    # Les coordonnées M2 sont exprimées dans le repère
    # des pixels de l'image originale décodée.
    orientation = image.getexif().get(
        274,
        1,
    )

    if orientation != 1:
        raise ValueError(
            "Unsupported EXIF orientation"
        )


# =========================================================
# 11. Vérification et décodage sécurisé
# =========================================================

def decode_verified_jpeg(
    content: bytes,
    expected_width: int,
    expected_height: int,
) -> Image.Image:
    """Vérifier un JPEG et retourner une image RGB indépendante."""

    if not isinstance(content, bytes):
        raise ValueError(
            "Image content must be bytes"
        )

    if not 0 < len(content) <= MAX_IMAGE_BYTES:
        raise ValueError(
            "Invalid image content size"
        )

    # Vérifier les dimensions attendues avant le décodage.
    for dimension in (
        expected_width,
        expected_height,
    ):

        if type(dimension) is not int or dimension <= 0:
            raise ValueError(
                "Expected dimensions must be positive integers"
            )

    if expected_width * expected_height > MAX_IMAGE_PIXELS:
        raise ValueError(
            "Expected image exceeds pixel limit"
        )

    # Vérifier les marqueurs JPEG SOI et EOI.
    # Cette politique stricte refuse également les données
    # supplémentaires placées après le marqueur final.
    if not content.startswith(b"\xff\xd8"):
        raise ValueError(
            "Missing JPEG start marker"
        )

    if not content.endswith(b"\xff\xd9"):
        raise ValueError(
            "Missing JPEG end marker"
        )

    # Ne pas accepter le décodage permissif des fichiers
    # tronqués si cette option Pillow a été activée ailleurs.
    from PIL import ImageFile

    if ImageFile.LOAD_TRUNCATED_IMAGES:
        raise RuntimeError(
            "Truncated image loading must be disabled"
        )

    try:

        with warnings.catch_warnings():

            # Transformer les alertes Pillow relatives
            # aux bombes de décompression en erreurs.
            warnings.simplefilter(
                "error",
                Image.DecompressionBombWarning,
            )

            # Première ouverture : contrôle de structure.
            with io.BytesIO(content) as buffer:

                with Image.open(
                    buffer,
                    formats=["JPEG"],
                ) as image:

                    validate_jpeg_properties(
                        image=image,
                        expected_width=expected_width,
                        expected_height=expected_height,
                    )

                    image.verify()

            # Deuxième ouverture : décodage complet.
            # Après verify(), Pillow exige une réouverture.
            with io.BytesIO(content) as buffer:

                with Image.open(
                    buffer,
                    formats=["JPEG"],
                ) as image:

                    validate_jpeg_properties(
                        image=image,
                        expected_width=expected_width,
                        expected_height=expected_height,
                    )

                    # Forcer le décodage de tous les pixels.
                    image.load()

                    # Normaliser les canaux sans modifier
                    # les dimensions ni le repère spatial.
                    rgb_image = image.convert("RGB")

                    return rgb_image

    except (
        Image.DecompressionBombError,
        Image.DecompressionBombWarning,
    ) as error:

        raise ValueError(
            "Unsafe image decompression"
        ) from error

    except (
        UnidentifiedImageError,
        OSError,
        SyntaxError,
    ) as error:

        raise ValueError(
            "Invalid or corrupted JPEG image"
        ) from error


# =========================================================
# 12. Chargement d'une image vérifiée
# =========================================================

def load_verified_image(
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    expected_image_sha256: str | None = None,
) -> VerifiedImage:
    """Charger et contrôler l'image associée à un candidat."""

    # Vérifier les métadonnées du candidat.
    validate_loaded_candidate(
        loaded
    )

    # Valider une empreinte de référence si elle existe.
    if expected_image_sha256 is not None:

        validate_sha256(
            expected_image_sha256,
            "expected_image_sha256",
        )

    # Lire une seule fois le contenu original du fichier.
    content = read_candidate_image_bytes(
        loaded=loaded,
        image_root=image_root,
    )

    # Calculer l'empreinte sur les octets réellement lus.
    image_sha256 = compute_image_sha256(
        content
    )

    # Comparer avec une référence externe facultative.
    if expected_image_sha256 is not None:

        if image_sha256 != expected_image_sha256:
            raise ValueError(
                "Image SHA-256 mismatch"
            )

    # Vérifier et décoder exactement les mêmes octets.
    with decode_verified_jpeg(
        content=content,
        expected_width=loaded.image_width,
        expected_height=loaded.image_height,
    ) as image:

        width, height = image.size

    # Conserver les octets originaux dans une structure
    # immuable afin d'éviter une nouvelle lecture disque
    # lors de l'extraction de la ROI.
    return VerifiedImage(
        image_path=loaded.candidate.image_path,
        image_sha256=image_sha256,
        width=width,
        height=height,
        content=content,
    )


# =========================================================
# 13. Décodage d'une image déjà vérifiée
# =========================================================

def decode_verified_image(
    verified: VerifiedImage,
) -> Image.Image:
    """Décoder les octets conservés dans VerifiedImage."""

    if not isinstance(verified, VerifiedImage):
        raise ValueError(
            "Expected a VerifiedImage instance"
        )

    validate_sha256(
        verified.image_sha256,
        "image_sha256",
    )

    # Vérifier la cohérence de l'objet avant utilisation.
    actual_sha256 = compute_image_sha256(
        verified.content
    )

    if actual_sha256 != verified.image_sha256:
        raise ValueError(
            "Verified image content hash mismatch"
        )

    return decode_verified_jpeg(
        content=verified.content,
        expected_width=verified.width,
        expected_height=verified.height,
    )

# =========================================================
# 14. Configuration des images de visualisation
# =========================================================

# Limiter la résolution de l'image globale affichée.
# Cette limite ne modifie pas les coordonnées originales.
MAX_OVERVIEW_SIZE = (1280, 960)

# Limiter la taille de chaque résultat PNG.
MAX_PNG_BYTES = 128 * 1024 * 1024

# Couleurs des rectangles de visualisation.
ROI_COLOR = (255, 40, 40)
CONTEXT_COLOR = (255, 180, 0)


# =========================================================
# 15. Validation du ratio de contexte
# =========================================================

def validate_context_ratio(
    context_ratio: float,
) -> float:
    """Valider la marge ajoutée autour de la détection."""

    if isinstance(context_ratio, bool):
        raise ValueError(
            "Context ratio cannot be a boolean"
        )

    if not isinstance(context_ratio, (int, float)):
        raise ValueError(
            "Context ratio must be numeric"
        )

    if not math.isfinite(context_ratio):
        raise ValueError(
            "Context ratio must be finite"
        )

    if not 0 <= context_ratio <= MAX_CONTEXT_RATIO:
        raise ValueError(
            "Context ratio outside allowed range"
        )

    return float(context_ratio)


# =========================================================
# 16. Validation des dimensions et coordonnées
# =========================================================

def validate_crop_box(
    box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
) -> None:
    """Vérifier une région entière dans les limites de l'image."""

    for dimension in (image_width, image_height):

        if type(dimension) is not int or dimension <= 0:
            raise ValueError(
                "Invalid image dimensions"
            )

    if not isinstance(box, tuple) or len(box) != 4:
        raise ValueError(
            "Crop box must contain four coordinates"
        )

    if any(type(value) is not int for value in box):
        raise ValueError(
            "Crop coordinates must be integers"
        )

    x1, y1, x2, y2 = box

    if not (
        0 <= x1 < x2 <= image_width
        and 0 <= y1 < y2 <= image_height
    ):
        raise ValueError(
            "Crop box outside image boundaries"
        )


# =========================================================
# 17. Conversion de la bounding box en pixels entiers
# =========================================================

def compute_crop_box(
    box: tuple[float, float, float, float],
    image_width: int,
    image_height: int,
) -> tuple[int, int, int, int]:
    """Convertir une détection flottante en région entière."""

    for dimension in (image_width, image_height):

        if type(dimension) is not int or dimension <= 0:
            raise ValueError(
                "Invalid image dimensions"
            )

    if not isinstance(box, tuple) or len(box) != 4:
        raise ValueError(
            "Expected four bounding box coordinates"
        )

    for value in box:

        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
        ):
            raise ValueError(
                "Invalid bounding box coordinate"
            )

    x1, y1, x2, y2 = box

    # Refuser les détections invalides plutôt que de
    # corriger silencieusement leurs coordonnées.
    if not (
        0 <= x1 < x2 <= image_width
        and 0 <= y1 < y2 <= image_height
    ):
        raise ValueError(
            "Bounding box outside image boundaries"
        )

    # Arrondir vers l'extérieur pour conserver
    # tous les pixels couverts par la détection.
    crop_box = (
        math.floor(x1),
        math.floor(y1),
        math.ceil(x2),
        math.ceil(y2),
    )

    validate_crop_box(
        crop_box,
        image_width,
        image_height,
    )

    return crop_box


# =========================================================
# 18. Calcul de la région de contexte
# =========================================================

def compute_context_box(
    crop_box: tuple[int, int, int, int],
    image_width: int,
    image_height: int,
    context_ratio: float = DEFAULT_CONTEXT_RATIO,
) -> tuple[int, int, int, int]:
    """Élargir la ROI sans dépasser les limites de l'image."""

    ratio = validate_context_ratio(
        context_ratio
    )

    validate_crop_box(
        crop_box,
        image_width,
        image_height,
    )

    x1, y1, x2, y2 = crop_box

    roi_width = x2 - x1
    roi_height = y2 - y1

    # Calculer une marge proportionnelle à la ROI.
    margin_x = math.ceil(
        roi_width * ratio
    )

    margin_y = math.ceil(
        roi_height * ratio
    )

    # Limiter uniquement le contexte aux frontières.
    context_box = (
        max(0, x1 - margin_x),
        max(0, y1 - margin_y),
        min(image_width, x2 + margin_x),
        min(image_height, y2 + margin_y),
    )

    validate_crop_box(
        context_box,
        image_width,
        image_height,
    )

    return context_box


# =========================================================
# 19. Encodage PNG sans perte
# =========================================================

def encode_image_png(
    image: Image.Image,
) -> bytes:
    """Encoder une image RGB en PNG dans la mémoire."""

    if not isinstance(image, Image.Image):
        raise ValueError(
            "Expected a Pillow image"
        )

    if image.mode != "RGB":
        raise ValueError(
            "Expected an RGB image"
        )

    width, height = image.size

    if width <= 0 or height <= 0:
        raise ValueError(
            "Cannot encode an empty image"
        )

    if width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            "Image exceeds pixel limit"
        )

    # Aucun fichier intermédiaire n'est écrit sur le disque.
    with io.BytesIO() as buffer:

        image.save(
            buffer,
            format="PNG",
            optimize=False,
            compress_level=6,
        )

        if buffer.tell() > MAX_PNG_BYTES:
            raise ValueError(
                "Encoded PNG exceeds maximum size"
            )

        return buffer.getvalue()


# =========================================================
# 20. Extraction d'une région de pixels
# =========================================================

def crop_image_region(
    image: Image.Image,
    box: tuple[int, int, int, int],
) -> Image.Image:
    """Extraire une région indépendante de l'image source."""

    if not isinstance(image, Image.Image):
        raise ValueError(
            "Expected a Pillow image"
        )

    if image.mode != "RGB":
        raise ValueError(
            "Expected an RGB image"
        )

    validate_crop_box(
        box,
        image.width,
        image.height,
    )

    # Pillow utilise des coordonnées semi-ouvertes :
    # [x1, x2) et [y1, y2).
    return image.crop(box)


# =========================================================
# 21. Dessin des rectangles de visualisation
# =========================================================

def draw_region_box(
    image: Image.Image,
    box: tuple[int, int, int, int],
    color: tuple[int, int, int],
    line_width: int,
) -> None:
    """Dessiner une région sur une image de visualisation."""

    validate_crop_box(
        box,
        image.width,
        image.height,
    )

    if type(line_width) is not int or line_width <= 0:
        raise ValueError(
            "Invalid rectangle line width"
        )

    x1, y1, x2, y2 = box

    # ImageDraw utilise des coordonnées inclusives.
    # Soustraire 1 aux limites droite et inférieure.
    rectangle = (
        x1,
        y1,
        x2 - 1,
        y2 - 1,
    )

    # Éviter un trait disproportionné sur une petite ROI.
    effective_width = min(
        line_width,
        max(1, min(x2 - x1, y2 - y1) // 2),
    )

    drawer = ImageDraw.Draw(image)

    drawer.rectangle(
        rectangle,
        outline=color,
        width=effective_width,
    )


# =========================================================
# 22. Création de l'image globale annotée
# =========================================================

def create_overview_image(
    image: Image.Image,
    crop_box: tuple[int, int, int, int],
    context_box: tuple[int, int, int, int],
) -> Image.Image:
    """Créer une copie globale avec les deux régions visibles."""

    if not isinstance(image, Image.Image):
        raise ValueError(
            "Expected a Pillow image"
        )

    if image.mode != "RGB":
        raise ValueError(
            "Expected an RGB image"
        )

    validate_crop_box(
        crop_box,
        image.width,
        image.height,
    )

    validate_crop_box(
        context_box,
        image.width,
        image.height,
    )

    x1, y1, x2, y2 = crop_box
    cx1, cy1, cx2, cy2 = context_box

    # Vérifier que le contexte contient entièrement la ROI.
    if not (
        cx1 <= x1
        and cy1 <= y1
        and cx2 >= x2
        and cy2 >= y2
    ):
        raise ValueError(
            "Context box must contain the ROI"
        )

    # Ne jamais dessiner directement sur l'image originale.
    overview = image.copy()

    try:

        line_width = max(
            2,
            round(
                min(image.width, image.height) / 250
            ),
        )

        # Rectangle orange : région de contexte.
        if context_box != crop_box:

            draw_region_box(
                image=overview,
                box=context_box,
                color=CONTEXT_COLOR,
                line_width=line_width,
            )

        # Rectangle rouge : détection originale.
        draw_region_box(
            image=overview,
            box=crop_box,
            color=ROI_COLOR,
            line_width=line_width,
        )

        # Réduire uniquement l'image de visualisation.
        # Conserver le rapport largeur/hauteur.
        overview.thumbnail(
            MAX_OVERVIEW_SIZE,
            resample=Image.Resampling.LANCZOS,
        )

        return overview

    except Exception:

        overview.close()
        raise


# =========================================================
# 23. Association du candidat et de l'image vérifiée
# =========================================================

def validate_verified_image_binding(
    loaded: LoadedCandidate,
    verified: VerifiedImage,
) -> None:
    """Vérifier la cohérence entre candidat et image."""

    validate_loaded_candidate(
        loaded
    )

    if not isinstance(verified, VerifiedImage):
        raise ValueError(
            "Expected a VerifiedImage instance"
        )

    if verified.image_path != loaded.candidate.image_path:
        raise ValueError(
            "Verified image path mismatch"
        )

    if (
        verified.width != loaded.image_width
        or verified.height != loaded.image_height
    ):
        raise ValueError(
            "Verified image dimensions mismatch"
        )

    validate_sha256(
        verified.image_sha256,
        "image_sha256",
    )

    actual_sha256 = compute_image_sha256(
        verified.content
    )

    if actual_sha256 != verified.image_sha256:
        raise ValueError(
            "Verified image hash mismatch"
        )


# =========================================================
# 24. Extraction complète à partir d'une image vérifiée
# =========================================================

def extract_verified_roi(
    loaded: LoadedCandidate,
    verified: VerifiedImage,
    context_ratio: float = DEFAULT_CONTEXT_RATIO,
) -> ExtractedROI:
    """Extraire les trois représentations visuelles M4."""

    ratio = validate_context_ratio(
        context_ratio
    )

    validate_verified_image_binding(
        loaded=loaded,
        verified=verified,
    )

    candidate = loaded.candidate

    # Calculer les coordonnées dans le repère original.
    crop_box = compute_crop_box(
        box=candidate.box,
        image_width=verified.width,
        image_height=verified.height,
    )

    context_box = compute_context_box(
        crop_box=crop_box,
        image_width=verified.width,
        image_height=verified.height,
        context_ratio=ratio,
    )

    # Décoder les octets vérifiés, sans relire le disque.
    with decode_verified_image(
        verified
    ) as original:

        # Extraire la ROI sans rectangle ni redimensionnement.
        with crop_image_region(
            original,
            crop_box,
        ) as roi:

            roi_png = encode_image_png(
                roi
            )

        # Extraire le contexte sans modification des pixels.
        with crop_image_region(
            original,
            context_box,
        ) as context:

            context_png = encode_image_png(
                context
            )

        # Créer une représentation globale annotée.
        with create_overview_image(
            image=original,
            crop_box=crop_box,
            context_box=context_box,
        ) as overview:

            overview_png = encode_image_png(
                overview
            )

    # Conserver la provenance complète de l'extraction.
    return ExtractedROI(
        candidate_id=loaded.candidate_id,
        image_path=candidate.image_path,
        image_sha256=verified.image_sha256,
        mining_report_sha256=loaded.mining_report_sha256,
        manifest_sha256=loaded.manifest_sha256,
        predictions_sha256=loaded.predictions_sha256,
        prediction_source=loaded.prediction_source,
        split=candidate.split,
        image_width=verified.width,
        image_height=verified.height,
        original_box=candidate.box,
        crop_box=crop_box,
        context_box=context_box,
        roi_png=roi_png,
        context_png=context_png,
        overview_png=overview_png,
    )


# =========================================================
# 25. Point d'entrée principal du module ROI
# =========================================================

def extract_candidate_roi(
    loaded: LoadedCandidate,
    image_root: str | Path = DEFAULT_IMAGE_ROOT,
    context_ratio: float = DEFAULT_CONTEXT_RATIO,
    expected_image_sha256: str | None = None,
) -> ExtractedROI:
    """Charger, vérifier et extraire la ROI d'un candidat M4."""

    # Valider la configuration avant tout accès au disque.
    ratio = validate_context_ratio(
        context_ratio
    )

    # Charger et contrôler l'image originale.
    verified = load_verified_image(
        loaded=loaded,
        image_root=image_root,
        expected_image_sha256=expected_image_sha256,
    )

    # Extraire les régions à partir des mêmes octets.
    return extract_verified_roi(
        loaded=loaded,
        verified=verified,
        context_ratio=ratio,
    )
