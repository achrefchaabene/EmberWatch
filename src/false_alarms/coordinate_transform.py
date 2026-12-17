
"""
Transformation des coordonnées des bounding boxes M2 vers M4.

Ce module permet de convertir les coordonnées exportées par M2
vers le repère original des images utilisées dans le pipeline M4.

Principes :
- aucune estimation automatique des dimensions manquantes ;
- aucune multiplication systématique par deux ;
- aucune modification du score de confiance ;
- aucun clipping silencieux des coordonnées ;
- rejet des transformations non documentées.
"""

from __future__ import annotations

import math

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, Sequence


# Version du contrat de transformation.
COORDINATE_TRANSFORM_VERSION = "1.0"


class CoordinateFrame(str, Enum):
    """
    Repères de coordonnées explicitement autorisés.

    ORIGINAL :
        Coordonnées exprimées dans l'image originale.

    RESIZED :
        Coordonnées exprimées dans une image redimensionnée,
        sans recadrage ni padding résiduel.
    """

    ORIGINAL = "original_image_pixels"
    RESIZED = "resized_image_pixels"


def validate_finite_number(
    value: int | float,
    name: str,
) -> float:
    """
    Vérifier qu'une valeur est numérique et finie.

    Les booléens sont refusés, même si Python les considère
    comme des sous-types des entiers.
    """

    if type(value) not in (int, float):
        raise TypeError(
            f"{name} must be an int or float."
        )

    try:
        result = float(value)

    except OverflowError as exc:
        raise ValueError(
            f"{name} must be finite."
        ) from exc

    if not math.isfinite(result):
        raise ValueError(
            f"{name} must be finite."
        )

    return result


@dataclass(frozen=True)
class ImageDimensions:
    """
    Dimensions d'une image dans un repère donné.

    Les dimensions doivent être des entiers strictement positifs.
    """

    width: int
    height: int

    def __post_init__(self) -> None:

        for name, value in (
            ("width", self.width),
            ("height", self.height),
        ):

            # Refuser les booléens et les nombres décimaux.
            if type(value) is not int:
                raise TypeError(
                    f"{name} must be an integer."
                )

            # Refuser les dimensions nulles ou négatives.
            if value <= 0:
                raise ValueError(
                    f"{name} must be strictly positive."
                )

    @property
    def area(self) -> int:
        """Retourner la surface totale de l'image."""

        return self.width * self.height

    def as_tuple(self) -> tuple[int, int]:
        """Retourner les dimensions sous forme de tuple."""

        return self.width, self.height


@dataclass(frozen=True)
class BoundingBox:
    """
    Bounding box au format XYXY avec confidence M2.

    Convention :
        x1, y1 : coin supérieur gauche.
        x2, y2 : coin inférieur droit.

    Les coordonnées peuvent être décimales.
    La confidence doit rester comprise entre 0 et 1.
    """

    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float

    def __post_init__(self) -> None:

        # Vérifier chaque valeur numérique.
        for name in (
            "x1",
            "y1",
            "x2",
            "y2",
            "confidence",
        ):

            value = validate_finite_number(
                getattr(self, name),
                name,
            )

            # Normaliser les valeurs en float malgré
            # l'immuabilité de la dataclass.
            object.__setattr__(self, name, value)

        # Vérifier les coordonnées minimales.
        if self.x1 < 0 or self.y1 < 0:
            raise ValueError(
                "Bounding box coordinates cannot be negative."
            )

        # Refuser les boxes dégénérées.
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError(
                "Bounding box must have positive dimensions."
            )

        # Vérifier la confiance du modèle M2.
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                "Confidence must be between 0 and 1."
            )

    @property
    def width(self) -> float:
        """Calculer la largeur de la bounding box."""

        return self.x2 - self.x1

    @property
    def height(self) -> float:
        """Calculer la hauteur de la bounding box."""

        return self.y2 - self.y1

    @property
    def area(self) -> float:
        """Calculer la surface de la bounding box."""

        return self.width * self.height

    @property
    def aspect_ratio(self) -> float:
        """Calculer le rapport largeur / hauteur."""

        return self.width / self.height

    @classmethod
    def from_sequence(
        cls,
        values: Sequence[int | float],
    ) -> BoundingBox:
        """
        Construire une box depuis le format JSONL M2.

        Format attendu :
            [x1, y1, x2, y2, confidence]
        """

        if not isinstance(values, (list, tuple)):
            raise TypeError(
                "Bounding box must be a list or tuple."
            )

        if len(values) != 5:
            raise ValueError(
                "Bounding box must contain exactly 5 values."
            )

        return cls(
            x1=values[0],
            y1=values[1],
            x2=values[2],
            y2=values[3],
            confidence=values[4],
        )

    def as_tuple(
        self,
    ) -> tuple[float, float, float, float, float]:
        """Retourner la box avec sa confidence."""

        return (
            self.x1,
            self.y1,
            self.x2,
            self.y2,
            self.confidence,
        )


def validate_box_bounds(
    box: BoundingBox,
    dimensions: ImageDimensions,
) -> None:
    """
    Vérifier qu'une box appartient entièrement à l'image.

    Les limites x2 = width et y2 = height sont autorisées
    dans la convention géométrique XYXY.

    Aucun clipping automatique n'est effectué.
    """

    if not isinstance(box, BoundingBox):
        raise TypeError(
            "box must be a BoundingBox instance."
        )

    if not isinstance(dimensions, ImageDimensions):
        raise TypeError(
            "dimensions must be an ImageDimensions instance."
        )

    if (
        box.x2 > dimensions.width
        or box.y2 > dimensions.height
    ):
        raise ValueError(
            "Bounding box exceeds image boundaries: "
            f"{box.as_tuple()} for "
            f"{dimensions.width}x{dimensions.height}."
        )


@dataclass(frozen=True)
class CoordinateTransform:
    """
    Contrat explicite de transformation vers l'image originale.

    source_dimensions :
        Dimensions réelles du repère des coordonnées M2.

    original_dimensions :
        Dimensions vérifiées de l'image originale.

    source_frame :
        Repère dans lequel M2 a exporté ses coordonnées.

    direct_resize_verified :
        Indique qu'un redimensionnement direct, sans crop
        ni padding résiduel, a été établi par la provenance.

        Cette information ne doit jamais être supposée
        automatiquement par le pipeline.
    """

    source_frame: CoordinateFrame

    source_dimensions: ImageDimensions

    original_dimensions: ImageDimensions

    direct_resize_verified: bool = False

    def __post_init__(self) -> None:

        # Vérifier que le repère est explicitement reconnu.
        if not isinstance(
            self.source_frame,
            CoordinateFrame,
        ):
            raise TypeError(
                "source_frame must be a CoordinateFrame."
            )

        # Vérifier les dimensions du repère source.
        if not isinstance(
            self.source_dimensions,
            ImageDimensions,
        ):
            raise TypeError(
                "Invalid source dimensions."
            )

        # Vérifier les dimensions de l'image originale.
        if not isinstance(
            self.original_dimensions,
            ImageDimensions,
        ):
            raise TypeError(
                "Invalid original dimensions."
            )

        # Vérifier le type du statut de provenance.
        if type(self.direct_resize_verified) is not bool:
            raise TypeError(
                "direct_resize_verified must be a boolean."
            )

        # Cas VAL : les coordonnées sont déjà originales.
        if self.source_frame is CoordinateFrame.ORIGINAL:

            if (
                self.source_dimensions
                != self.original_dimensions
            ):
                raise ValueError(
                    "Original coordinate frame requires "
                    "identical source and original dimensions."
                )

        # Cas TRAIN : les coordonnées sont redimensionnées.
        elif self.source_frame is CoordinateFrame.RESIZED:

            if not self.direct_resize_verified:
                raise ValueError(
                    "Direct resize provenance must be verified."
                )

    @property
    def scale_x(self) -> float:
        """Calculer le facteur horizontal."""

        return (
            self.original_dimensions.width
            / self.source_dimensions.width
        )

    @property
    def scale_y(self) -> float:
        """Calculer le facteur vertical."""

        return (
            self.original_dimensions.height
            / self.source_dimensions.height
        )

    @property
    def is_identity(self) -> bool:
        """Identifier une transformation géométrique identité."""

        return (
            self.source_dimensions
            == self.original_dimensions
        )

    def to_metadata(self) -> dict:
        """
        Générer les métadonnées nécessaires à la traçabilité.

        Le statut de provenance décrit une information
        fournie au module, pas une preuve indépendante.
        """

        return {
            "transform_version": (
                COORDINATE_TRANSFORM_VERSION
            ),

            "source_frame": self.source_frame.value,

            "target_frame": (
                CoordinateFrame.ORIGINAL.value
            ),

            "source_width": (
                self.source_dimensions.width
            ),

            "source_height": (
                self.source_dimensions.height
            ),

            "original_width": (
                self.original_dimensions.width
            ),

            "original_height": (
                self.original_dimensions.height
            ),

            "scale_x": self.scale_x,

            "scale_y": self.scale_y,

            "direct_resize_verified": (
                self.direct_resize_verified
            ),

            "identity_transform": self.is_identity,
        }


def transform_box_to_original(
    box: BoundingBox,
    transform: CoordinateTransform,
) -> BoundingBox:
    """
    Convertir une bounding box vers le repère original.

    Formules :
        x_original = x_source * scale_x
        y_original = y_source * scale_y

    La confidence M2 est conservée sans modification.
    """

    # Vérifier le contrat de transformation.
    if not isinstance(
        transform,
        CoordinateTransform,
    ):
        raise TypeError(
            "transform must be a CoordinateTransform instance."
        )

    # Valider la box dans son repère source.
    validate_box_bounds(
        box,
        transform.source_dimensions,
    )

    # Éviter toute opération numérique inutile
    # pour les coordonnées déjà originales.
    if transform.is_identity:
        return box

    # Convertir chaque axe indépendamment.
    # Une coordonnée exactement sur le bord source
    # est placée exactement sur le bord original
    # afin d'éviter les erreurs d'arrondi flottant.
    def scale_coordinate(
        value: float,
        source_limit: int,
        original_limit: int,
        factor: float,
    ) -> float:

        if value == source_limit:
            return float(original_limit)

        return value * factor

    original_box = BoundingBox(

        x1=scale_coordinate(
            box.x1,
            transform.source_dimensions.width,
            transform.original_dimensions.width,
            transform.scale_x,
        ),

        y1=scale_coordinate(
            box.y1,
            transform.source_dimensions.height,
            transform.original_dimensions.height,
            transform.scale_y,
        ),

        x2=scale_coordinate(
            box.x2,
            transform.source_dimensions.width,
            transform.original_dimensions.width,
            transform.scale_x,
        ),

        y2=scale_coordinate(
            box.y2,
            transform.source_dimensions.height,
            transform.original_dimensions.height,
            transform.scale_y,
        ),

        confidence=box.confidence,
    )

    # Vérifier également la box après transformation.
    validate_box_bounds(
        original_box,
        transform.original_dimensions,
    )

    return original_box


def transform_boxes_to_original(
    boxes: Iterable[BoundingBox],
    transform: CoordinateTransform,
) -> tuple[BoundingBox, ...]:
    """
    Convertir plusieurs bounding boxes.

    L'ordre et le nombre de boxes sont conservés.
    Aucune box n'est supprimée silencieusement.

    Une box invalide provoque une exception.
    """

    if not isinstance(
        transform,
        CoordinateTransform,
    ):
        raise TypeError(
            "transform must be a CoordinateTransform instance."
        )

    return tuple(
        transform_box_to_original(
            box,
            transform,
        )
        for box in boxes
    )
