"""
Module M1 - Telechargement automatise des archives FIgLib.

Projet : EmberWatch
Responsable : Role B

Ce module assure la decouverte, le telechargement
et l'extraction securisee des archives officielles.
"""

import re
from pathlib import PurePosixPath
from urllib.parse import urljoin, urlparse, unquote

import requests
from bs4 import BeautifulSoup


# Adresse officielle du repertoire des archives.
ARCHIVE_INDEX_URL = (
    "https://cdn.hpwren.ucsd.edu/"
    "HPWREN-FIgLib-Data/Tar/index.html"
)

# Delai maximal des requetes HTTP.
TIMEOUT = 60


def get_archive_urls(
    index_url: str = ARCHIVE_INDEX_URL,
) -> dict[str, str]:
    """
    Recuperer les archives officielles FIgLib.

    Retourne un dictionnaire associant chaque
    identifiant de sequence a son URL de telechargement.
    """

    # Recuperer la page officielle.
    response = requests.get(
        index_url,
        timeout=TIMEOUT,
    )

    # Propager les erreurs HTTP.
    response.raise_for_status()

    # Analyser le contenu HTML.
    soup = BeautifulSoup(
        response.text,
        "html.parser",
    )

    archives = {}

    # Parcourir les liens disponibles.
    for link in soup.find_all("a", href=True):

        href = link["href"]

        # Selectionner les archives compressees.
        if not href.lower().endswith((".tgz", ".tar.gz")):
            continue

        archive_url = urljoin(index_url, href)
        parsed = urlparse(archive_url)

        # Accepter uniquement le serveur officiel.
        if (
            parsed.scheme != "https"
            or parsed.netloc != "cdn.hpwren.ucsd.edu"
        ):
            continue

        # Verifier le repertoire officiel.
        filename = PurePosixPath(
            unquote(parsed.path)
        ).name

        expected_path = (
            "/HPWREN-FIgLib-Data/Tar/" + filename
        )

        if unquote(parsed.path) != expected_path:
            continue

        # Extraire l'identifiant de la sequence.
        sequence_id = filename.removesuffix(
            ".tgz"
        ).removesuffix(".tar.gz")

        # Verifier le format de l'identifiant.
        if not re.fullmatch(
            r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
            sequence_id,
        ):
            continue

        # Refuser les URL contradictoires.
        if (
            sequence_id in archives
            and archives[sequence_id] != archive_url
        ):
            raise ValueError(
                f"Archives contradictoires : {sequence_id}"
            )

        archives[sequence_id] = archive_url

    # Verifier que des archives ont ete trouvees.
    if not archives:
        raise ValueError(
            "Aucune archive FIgLib valide trouvee"
        )

    # Retourner un dictionnaire trie et reproductible.
    return dict(sorted(archives.items()))


import hashlib
from pathlib import Path
from tqdm import tqdm


def download_archive(
    sequence_id: str,
    archive_url: str,
    output_dir: Path = Path("data/raw/figlib_archives"),
) -> dict:
    """
    Telecharger une archive FIgLib de maniere securisee.

    Retourne les informations de tracabilite :
    identifiant, chemin, taille et empreinte SHA256.
    """

    # Verifier le format de l'identifiant.
    if not re.fullmatch(
        r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
        sequence_id,
    ):
        raise ValueError(
            f"Identifiant invalide : {sequence_id}"
        )

    # Verifier le domaine et le chemin de l'archive.
    parsed = urlparse(archive_url)

    allowed_paths = {
        f"/HPWREN-FIgLib-Data/Tar/{sequence_id}.tgz",
        f"/HPWREN-FIgLib-Data/Tar/{sequence_id}.tar.gz",
    }

    if (
        parsed.scheme != "https"
        or parsed.netloc != "cdn.hpwren.ucsd.edu"
        or unquote(parsed.path) not in allowed_paths
        or parsed.query
        or parsed.fragment
    ):
        raise ValueError(
            f"URL archive invalide : {archive_url}"
        )

    # Preparer le dossier de destination.
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    output = output_dir / f"{sequence_id}.tgz"
    temp_file = output.with_suffix(".tgz.part")

    # Proteger les archives deja presentes.
    if output.exists():
        raise FileExistsError(
            f"Archive deja presente : {output}"
        )

    sha256 = hashlib.sha256()
    downloaded = 0
    created_temp = False

    try:

        # Ouvrir une connexion en mode streaming.
        with requests.get(
            archive_url,
            stream=True,
            timeout=TIMEOUT,
            allow_redirects=False,
            headers={"Accept-Encoding": "identity"},
        ) as response:

            response.raise_for_status()

            # Refuser les redirections inattendues.
            if response.status_code != 200:
                raise ValueError(
                    f"Statut HTTP inattendu : "
                    f"{response.status_code}"
                )

            # Recuperer la taille annoncee.
            total = int(
                response.headers.get("Content-Length", 0)
            )

            # Creer un fichier temporaire sans ecrasement.
            with temp_file.open("xb") as file:

                created_temp = True

                with tqdm(
                    total=total or None,
                    unit="B",
                    unit_scale=True,
                    desc=sequence_id,
                ) as progress:

                    # Telecharger par blocs de 1 MiB.
                    for chunk in response.iter_content(
                        chunk_size=1024 * 1024
                    ):

                        if chunk:
                            file.write(chunk)
                            sha256.update(chunk)

                            downloaded += len(chunk)
                            progress.update(len(chunk))

        # Refuser les archives vides.
        if downloaded == 0:
            raise ValueError("Archive vide")

        # Verifier la taille annoncee par le serveur.
        if total and downloaded != total:
            raise ValueError(
                "Archive incomplete : taille incorrecte"
            )

        # Verifier la signature GZIP.
        with temp_file.open("rb") as file:

            if file.read(2) != b"\x1f\x8b":
                raise ValueError(
                    "Signature GZIP invalide"
                )

        # Publier le fichier apres les controles.
        temp_file.rename(output)

    except BaseException:

        # Nettoyer uniquement le fichier cree par cet appel.
        if created_temp:
            temp_file.unlink(missing_ok=True)

        raise

    # Retourner les informations de tracabilite.
    return {
        "sequence_id": sequence_id,
        "archive_url": archive_url,
        "archive_path": str(output),
        "size_bytes": downloaded,
        "sha256": sha256.hexdigest(),
        "status": "downloaded",
    }


import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime


# Codes HTTP correspondant aux erreurs temporaires.
RETRYABLE_HTTP_CODES = {
    429, 500, 502, 503, 504
}


def get_retry_delay(
    error: Exception,
    default_delay: float,
) -> float:
    """
    Calculer le delai avant une nouvelle tentative.

    Respecter Retry-After lorsque le serveur le fournit.
    """

    response = getattr(error, "response", None)

    if response is None:
        return default_delay

    retry_after = response.headers.get("Retry-After")

    if not retry_after:
        return default_delay

    try:

        # Retry-After exprime en secondes.
        delay = int(retry_after)

        return max(default_delay, delay)

    except ValueError:

        try:

            # Retry-After exprime sous forme de date HTTP.
            retry_date = parsedate_to_datetime(
                retry_after
            )

            if retry_date.tzinfo is None:
                retry_date = retry_date.replace(
                    tzinfo=timezone.utc
                )

            now = datetime.now(timezone.utc)

            delay = (
                retry_date - now
            ).total_seconds()

            return max(default_delay, delay)

        except (ValueError, TypeError, OverflowError):

            return default_delay


def download_archive_with_retry(
    sequence_id: str,
    archive_url: str,
    output_dir: Path = Path("data/raw/figlib_archives"),
    max_attempts: int = 4,
    base_delay: float = 2.0,
) -> dict:
    """
    Telecharger une archive avec reprise automatique
    en cas d'erreur reseau temporaire.
    """

    # Verifier les parametres du mecanisme de retry.
    if max_attempts < 1:
        raise ValueError("max_attempts doit etre positif")

    if base_delay < 0:
        raise ValueError("base_delay doit etre positif ou nul")

    # Executer les tentatives successives.
    for attempt in range(1, max_attempts + 1):

        try:

            result = download_archive(
                sequence_id=sequence_id,
                archive_url=archive_url,
                output_dir=output_dir,
            )

            # Enregistrer le nombre de tentatives.
            result["attempts"] = attempt

            return result

        except requests.exceptions.SSLError:

            # Ne pas reessayer une erreur de securite TLS.
            raise

        except requests.HTTPError as error:

            response = error.response

            status = (
                response.status_code
                if response is not None
                else None
            )

            # Propager les erreurs HTTP permanentes.
            if status not in RETRYABLE_HTTP_CODES:
                raise

            if attempt == max_attempts:
                raise

            # Calculer le delai exponentiel.
            delay = base_delay * (2 ** (attempt - 1))

            delay = get_retry_delay(error, delay)

            print(
                f"[RETRY] {sequence_id} | "
                f"HTTP {status} | "
                f"Tentative {attempt}/{max_attempts} | "
                f"Attente : {delay:.1f}s"
            )

            time.sleep(delay)

        except (
            requests.Timeout,
            requests.ConnectionError,
            requests.exceptions.ChunkedEncodingError,
        ) as error:

            # Propager l'erreur apres la derniere tentative.
            if attempt == max_attempts:
                raise

            delay = base_delay * (2 ** (attempt - 1))

            print(
                f"[RETRY] {sequence_id} | "
                f"{type(error).__name__} | "
                f"Tentative {attempt}/{max_attempts} | "
                f"Attente : {delay:.1f}s"
            )

            time.sleep(delay)


import tarfile
import shutil

from pathlib import PurePosixPath
from tempfile import TemporaryDirectory
from PIL import Image


# Limites de securite configurables.
MAX_ARCHIVE_MEMBERS = 10000
MAX_UNCOMPRESSED_BYTES = 2 * 1024 ** 3
MAX_IMAGE_BYTES = 50 * 1024 ** 2


def extract_archive(
    sequence_id: str,
    archive_path: Path,
    output_root: Path = Path("data/raw/figlib"),
    expected_filenames: set[str] | None = None,
) -> dict:
    """
    Extraire uniquement les images JPEG d'une archive FIgLib.

    Verifier les chemins, les tailles, les doublons
    et l'integrite des images avant publication.
    """

    # Verifier le format de l'identifiant.
    if not re.fullmatch(
        r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
        sequence_id,
    ):
        raise ValueError("Identifiant de sequence invalide")

    archive_path = Path(archive_path)
    output_root = Path(output_root)

    # Verifier la presence de l'archive.
    if not archive_path.is_file():
        raise FileNotFoundError(archive_path)

    output_root.mkdir(parents=True, exist_ok=True)

    output_dir = output_root / sequence_id

    # Ne jamais remplacer une sequence existante.
    if output_dir.exists():
        raise FileExistsError(
            f"Sequence deja presente : {output_dir}"
        )

    extracted_names = set()
    seen_paths = set()

    member_count = 0
    total_bytes = 0
    ignored_files = 0

    # Extraire dans un dossier temporaire isole.
    with TemporaryDirectory(
        prefix=".figlib_",
        dir=output_root,
    ) as temp:

        staging = Path(temp) / sequence_id
        staging.mkdir()

        # Lire progressivement les membres de l'archive.
        with tarfile.open(archive_path, "r:gz") as archive:

            for member in archive:

                member_count += 1

                if member_count > MAX_ARCHIVE_MEMBERS:
                    raise ValueError(
                        "Nombre maximal de membres depasse"
                    )

                path = PurePosixPath(member.name)

                # Refuser les chemins dangereux.
                if (
                    path.is_absolute()
                    or ".." in path.parts
                    or "\\" in member.name
                    or ":" in member.name
                    or not path.parts
                ):
                    raise ValueError(
                        f"Chemin dangereux : {member.name}"
                    )

                # Verifier le dossier racine.
                if path.parts[0] != sequence_id:
                    raise ValueError(
                        f"Racine inattendue : {member.name}"
                    )

                # Refuser les liens et fichiers speciaux.
                if not (
                    member.isfile() or member.isdir()
                ):
                    raise ValueError(
                        f"Type interdit : {member.name}"
                    )

                # Detecter les doublons de chemins.
                path_key = path.as_posix().casefold()

                if path_key in seen_paths:
                    raise ValueError(
                        f"Chemin duplique : {member.name}"
                    )

                seen_paths.add(path_key)

                if member.isdir():
                    continue

                # Limiter la taille totale decompressee.
                if member.size < 0:
                    raise ValueError("Taille negative")

                total_bytes += member.size

                if total_bytes > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError(
                        "Taille maximale decompressee depassee"
                    )

                # Ignorer les fichiers autres que JPEG.
                if path.suffix.lower() != ".jpg":
                    ignored_files += 1
                    continue

                # Verifier la structure du chemin JPEG.
                if len(path.parts) != 2:
                    raise ValueError(
                        f"Structure JPEG inattendue : {member.name}"
                    )

                filename = path.name

                # Verifier le format officiel du nom.
                if not re.fullmatch(
                    r"\d+_[+-]\d+\.jpg",
                    filename,
                ):
                    raise ValueError(
                        f"Nom JPEG invalide : {filename}"
                    )

                # Limiter la taille individuelle.
                if not 0 < member.size <= MAX_IMAGE_BYTES:
                    raise ValueError(
                        f"Taille JPEG invalide : {filename}"
                    )

                destination = staging / filename

                # Extraire uniquement le fichier autorise.
                source = archive.extractfile(member)

                if source is None:
                    raise ValueError(
                        f"Lecture impossible : {filename}"
                    )

                with source:
                    with destination.open("xb") as target:
                        shutil.copyfileobj(source, target)

                # Verifier la taille du fichier extrait.
                if destination.stat().st_size != member.size:
                    raise ValueError(
                        f"Extraction incomplete : {filename}"
                    )

                # Verifier le format et l'integrite JPEG.
                with Image.open(destination) as image:

                    if image.format != "JPEG":
                        raise ValueError(
                            f"Format invalide : {filename}"
                        )

                    image.verify()

                # Forcer le decodage complet de l'image.
                with Image.open(destination) as image:
                    image.load()

                extracted_names.add(filename)

        # Refuser les sequences sans images.
        if not extracted_names:
            raise ValueError(
                "Aucune image JPEG valide dans l'archive"
            )

        # Comparer avec les noms de la source officielle.
        if expected_filenames is not None:

            missing = expected_filenames - extracted_names
            extra = extracted_names - expected_filenames

            if missing or extra:
                raise ValueError(
                    f"Inventaire JPEG incoherent : "
                    f"{len(missing)} manquants, "
                    f"{len(extra)} supplementaires"
                )

        # Verifier a nouveau la destination.
        if output_dir.exists():
            raise FileExistsError(output_dir)

        # Publier uniquement la sequence validee.
        staging.rename(output_dir)

    return {
        "sequence_id": sequence_id,
        "archive_path": str(archive_path),
        "output_dir": str(output_dir),
        "image_count": len(extracted_names),
        "ignored_files": ignored_files,
        "member_count": member_count,
        "inventory_verified": expected_filenames is not None,
        "status": "extracted",
    }



def validate_existing_sequence(
    sequence_id: str,
    expected_filenames: set[str],
    output_root: Path = Path("data/raw/figlib"),
) -> dict:
    """
    Verifier une sequence FIgLib deja presente localement.

    Identifier les images manquantes, supplementaires
    et invalides sans modifier les fichiers existants.
    """

    # Verifier le format de l'identifiant.
    if not re.fullmatch(
        r"\d{8}(?:\.\d{6})?[_-][A-Za-z0-9_-]+",
        sequence_id,
    ):
        raise ValueError("Identifiant de sequence invalide")

    # Refuser un inventaire de reference vide.
    expected_filenames = set(expected_filenames)

    if not expected_filenames:
        raise ValueError("Inventaire JPEG vide")

    # Verifier les noms attendus.
    for filename in expected_filenames:

        if not re.fullmatch(
            r"\d+_[+-]\d+\.jpg",
            filename,
        ):
            raise ValueError(
                f"Nom JPEG attendu invalide : {filename}"
            )

    output_dir = Path(output_root) / sequence_id

    local_filenames = set()
    invalid_filenames = []

    # Refuser les liens symboliques et chemins invalides.
    if output_dir.is_symlink():
        raise ValueError("Dossier symbolique interdit")

    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError("Destination invalide")

    # Examiner les fichiers locaux sans les modifier.
    if output_dir.is_dir():

        for path in sorted(output_dir.iterdir()):

            if path.suffix.lower() != ".jpg":
                continue

            local_filenames.add(path.name)

            try:

                # Refuser les liens et fichiers non reguliers.
                if path.is_symlink() or not path.is_file():
                    raise ValueError("Fichier local invalide")

                # Verifier la taille individuelle.
                if not 0 < path.stat().st_size <= MAX_IMAGE_BYTES:
                    raise ValueError("Taille JPEG invalide")

                # Verifier le format et l'integrite.
                with Image.open(path) as image:

                    if image.format != "JPEG":
                        raise ValueError("Format JPEG invalide")

                    image.verify()

                # Forcer le decodage complet.
                with Image.open(path) as image:
                    image.load()

            except (
                OSError,
                ValueError,
                SyntaxError,
                Image.DecompressionBombError,
            ):

                invalid_filenames.append(path.name)

    # Comparer les fichiers locaux avec la reference.
    missing = expected_filenames - local_filenames
    extra = local_filenames - expected_filenames

    valid_expected = (
        expected_filenames
        & local_filenames
    ) - set(invalid_filenames)

    # Determiner le statut de la sequence.
    if not output_dir.exists():
        status = "missing"

    elif invalid_filenames or extra:
        status = "invalid"

    elif missing:
        status = "partial"

    else:
        status = "complete"

    # Retourner un rapport detaille.
    return {
        "sequence_id": sequence_id,
        "output_dir": str(output_dir),
        "expected_count": len(expected_filenames),
        "local_count": len(local_filenames),
        "valid_count": len(valid_expected),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "invalid_count": len(invalid_filenames),
        "missing_filenames": sorted(missing),
        "extra_filenames": sorted(extra),
        "invalid_filenames": sorted(invalid_filenames),
        "status": status,
    }



import gzip


def validate_gzip_integrity(
    archive_path: Path,
    max_bytes: int = MAX_UNCOMPRESSED_BYTES,
) -> dict:
    """
    Verifier l'integrite complete d'une archive GZIP.
    """

    archive_path = Path(archive_path)

    # Verifier la presence de l'archive.
    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Archive introuvable : {archive_path}"
        )

    # Verifier la limite de decompression.
    if max_bytes <= 0:
        raise ValueError("Limite de decompression invalide")

    compressed_bytes = archive_path.stat().st_size

    if compressed_bytes == 0:
        raise ValueError("Archive vide")

    total_bytes = 0

    # Lire le flux complet et verifier le CRC32.
    with gzip.open(archive_path, "rb") as stream:

        while True:

            chunk = stream.read(1024 * 1024)

            if not chunk:
                break

            total_bytes += len(chunk)

            # Limiter la taille de decompression.
            if total_bytes > max_bytes:
                raise ValueError(
                    "Limite de decompression depassee"
                )

    # Refuser un contenu vide.
    if total_bytes == 0:
        raise ValueError("Contenu GZIP vide")

    # Retourner le rapport de validation.
    return {
        "archive_path": str(archive_path),
        "compressed_bytes": compressed_bytes,
        "uncompressed_bytes": total_bytes,
        "gzip_verified": True,
        "status": "valid",
    }



def plan_sequence_download(
    sequence_id: str,
    expected_filenames: set[str],
    output_root: Path = Path("data/raw/figlib"),
    archive_root: Path = Path("data/raw/figlib_archives"),
) -> dict:
    """
    Determiner l'action necessaire pour reprendre
    le traitement d'une sequence FIgLib.

    Cette fonction ne modifie aucun fichier.
    """

    # Verifier les images deja disponibles.
    validation = validate_existing_sequence(
        sequence_id=sequence_id,
        expected_filenames=expected_filenames,
        output_root=output_root,
    )

    local_status = validation["status"]

    archive_path = (
        Path(archive_root) / f"{sequence_id}.tgz"
    )

    archive_status = "not_checked"
    archive_error = ""

    # Une sequence complete ne necessite aucun traitement.
    if local_status == "complete":

        action = "skip_complete"

    # Proteger les sequences contenant des anomalies.
    elif local_status == "invalid":

        action = "manual_review"

    else:

        # Verifier une archive deja disponible.
        if archive_path.is_symlink():

            archive_status = "invalid"
            archive_error = "Lien symbolique interdit"

        elif archive_path.exists():

            try:

                validate_gzip_integrity(archive_path)

                archive_status = "valid"

            except (OSError, EOFError, ValueError) as error:

                archive_status = "invalid"
                archive_error = str(error)

        else:

            archive_status = "missing"

        # Determiner l'action sans supprimer de fichiers.
        if archive_status == "invalid":

            action = "manual_review"

        elif local_status == "partial":

            if archive_status == "valid":
                action = "repair_from_archive"
            else:
                action = "download_repair"

        elif archive_status == "valid":

            action = "extract_existing_archive"

        else:

            action = "download_extract"

    # Retourner le plan de reprise.
    return {
        **validation,
        "archive_path": str(archive_path),
        "archive_status": archive_status,
        "archive_error": archive_error,
        "action": action,
    }



def repair_partial_sequence(
    sequence_id: str,
    archive_path: Path,
    expected_filenames: set[str],
    output_root: Path = Path("data/raw/figlib"),
) -> dict:
    """
    Completer une sequence partielle sans ecraser
    les images deja presentes.
    """

    output_root = Path(output_root)

    # Verifier l'etat initial de la sequence.
    initial = validate_existing_sequence(
        sequence_id,
        expected_filenames,
        output_root,
    )

    if initial["status"] != "partial":
        raise ValueError(
            "La sequence doit etre partielle"
        )

    # Verifier l'integrite complete de l'archive.
    validate_gzip_integrity(archive_path)

    sequence_dir = output_root / sequence_id
    added_files = []

    # Extraire dans un dossier temporaire sur le meme disque.
    with TemporaryDirectory(
        prefix=".repair_",
        dir=output_root,
    ) as temp:

        staging_root = Path(temp)

        extract_archive(
            sequence_id=sequence_id,
            archive_path=archive_path,
            output_root=staging_root,
            expected_filenames=expected_filenames,
        )

        extracted_dir = staging_root / sequence_id

        # Comparer toutes les images deja presentes.
        existing = (
            expected_filenames
            - set(initial["missing_filenames"])
        )

        for filename in sorted(existing):

            local_hash = hashlib.sha256(
                (sequence_dir / filename).read_bytes()
            ).hexdigest()

            archive_hash = hashlib.sha256(
                (extracted_dir / filename).read_bytes()
            ).hexdigest()

            if local_hash != archive_hash:
                raise ValueError(
                    f"Image locale differente : {filename}"
                )

        try:

            # Ajouter uniquement les images manquantes.
            for filename in initial["missing_filenames"]:

                source = extracted_dir / filename
                destination = sequence_dir / filename

                # Le mode xb interdit tout ecrasement.
                with source.open("rb") as src:

                    with destination.open("xb") as dst:

                        added_files.append(destination)

                        shutil.copyfileobj(src, dst)

            # Valider la sequence finale.
            final = validate_existing_sequence(
                sequence_id,
                expected_filenames,
                output_root,
            )

            if final["status"] != "complete":
                raise ValueError(
                    "La sequence finale est incomplete"
                )

        except BaseException:

            # Annuler uniquement les nouveaux ajouts.
            for path in reversed(added_files):
                path.unlink(missing_ok=True)

            raise

    # Retourner le rapport de reparation.
    return {
        "sequence_id": sequence_id,
        "initial_count": initial["local_count"],
        "added_count": len(added_files),
        "final_count": final["valid_count"],
        "status": "repaired",
    }



def process_sequence(
    sequence_id: str,
    archive_url: str,
    expected_filenames: set[str],
    output_root: Path = Path("data/raw/figlib"),
    archive_root: Path = Path("data/raw/figlib_archives"),
) -> dict:
    """
    Traiter une sequence FIgLib avec reprise automatique.

    Ne jamais ecraser les images ou archives existantes.
    """

    output_root = Path(output_root)
    archive_root = Path(archive_root)
    expected_filenames = set(expected_filenames)

    # Determiner l'action necessaire.
    plan = plan_sequence_download(
        sequence_id=sequence_id,
        expected_filenames=expected_filenames,
        output_root=output_root,
        archive_root=archive_root,
    )

    action = plan["action"]
    archive_path = Path(plan["archive_path"])

    download_info = {}
    processing_info = {}

    # Ignorer une sequence deja complete.
    if action == "skip_complete":

        return {
            **plan,
            "processing_status": "skipped",
        }

    # Proteger les donnees contenant des anomalies.
    if action == "manual_review":

        return {
            **plan,
            "processing_status": "manual_review",
        }

    # Refuser une action inconnue.
    allowed_actions = {
        "download_extract",
        "extract_existing_archive",
        "download_repair",
        "repair_from_archive",
    }

    if action not in allowed_actions:
        raise ValueError(f"Action inconnue : {action}")

    # Telecharger uniquement si necessaire.
    if action in {
        "download_extract",
        "download_repair",
    }:

        download_info = download_archive_with_retry(
            sequence_id=sequence_id,
            archive_url=archive_url,
            output_dir=archive_root,
        )

        archive_path = Path(
            download_info["archive_path"]
        )

    # Traiter une sequence absente.
    if action in {
        "download_extract",
        "extract_existing_archive",
    }:

        validate_gzip_integrity(archive_path)

        processing_info = extract_archive(
            sequence_id=sequence_id,
            archive_path=archive_path,
            output_root=output_root,
            expected_filenames=expected_filenames,
        )

    # Completer une sequence partielle.
    elif action in {
        "download_repair",
        "repair_from_archive",
    }:

        processing_info = repair_partial_sequence(
            sequence_id=sequence_id,
            archive_path=archive_path,
            expected_filenames=expected_filenames,
            output_root=output_root,
        )

    # Verifier la sequence apres traitement.
    final = validate_existing_sequence(
        sequence_id=sequence_id,
        expected_filenames=expected_filenames,
        output_root=output_root,
    )

    if final["status"] != "complete":

        raise ValueError(
            f"Sequence finale invalide : {sequence_id}"
        )

    # Retourner un rapport structure.
    return {
        **final,
        "action": action,
        "archive_path": str(archive_path),
        "download_info": download_info,
        "processing_info": processing_info,
        "processing_status": "completed",
    }
