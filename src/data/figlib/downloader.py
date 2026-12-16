
"""
Module M1 — Téléchargement automatisé du dataset FIgLib.

Objectifs :
- Extraire les liens des séquences depuis le site HPWREN.
- Extraire les liens des images JPG.
- Télécharger et valider les images.
- Préparer les données pour le pipeline M1.

Projet : EmberWatch
Responsable : Role B
"""

import re
from urllib.parse import urljoin

import requests
from bs4 import BeautifulSoup


# URL officielle de l'index FIgLib.
BASE_URL = (
    "https://cdn.hpwren.ucsd.edu/"
    "HPWREN-FIgLib-Data/index.html"
)

# Durée maximale d'attente d'une requête HTTP.
TIMEOUT = 60


def get_sequence_urls(url: str = BASE_URL) -> list[str]:
    """
    Extraire les URL des séquences disponibles sur FIgLib.

    Paramètre :
        url : adresse de la page principale du dataset.

    Retour :
        Liste triée des URL uniques des séquences.
    """

    # Récupérer le contenu HTML de la page.
    response = requests.get(url, timeout=TIMEOUT)

    # Détecter les éventuelles erreurs HTTP.
    response.raise_for_status()

    # Analyser le contenu HTML.
    soup = BeautifulSoup(response.text, "html.parser")

    # Utiliser un ensemble pour éviter les doublons.
    sequence_urls = set()

    # Parcourir toutes les balises contenant un lien.
    for link in soup.find_all("a", href=True):

        href = link["href"]

        # Identifier les liens correspondant aux séquences.
        # Le nom commence par une date au format AAAAMMJJ.
        if re.fullmatch(r"\d{8}[^/]*/index\.html", href):

            # Transformer le lien relatif en URL absolue.
            sequence_url = urljoin(url, href)

            # Ajouter le lien à la collection.
            sequence_urls.add(sequence_url)

    # Détecter une éventuelle modification de la page source.
    if not sequence_urls:
        raise ValueError(
            "Aucune séquence FIgLib trouvée sur la page."
        )

    # Retourner une liste triée et sans doublons.
    return sorted(sequence_urls)


def get_image_urls(sequence_url: str) -> list[str]:
    """
    Extraire les URL uniques des images JPG d'une sequence FIgLib.
    """

    # Recuperer la page HTML de la sequence.
    response = requests.get(sequence_url, timeout=TIMEOUT)

    # Verifier le statut de la requete HTTP.
    response.raise_for_status()

    # Analyser le contenu HTML.
    soup = BeautifulSoup(response.text, "html.parser")

    # Utiliser un ensemble pour eviter les doublons.
    image_urls = set()

    # Parcourir les liens de la page.
    for link in soup.find_all("a", href=True):
        href = link["href"]

        # Identifier les fichiers JPG.
        if href.lower().endswith(".jpg"):
            image_url = urljoin(sequence_url, href)
            image_urls.add(image_url)

    # Verifier la presence des images.
    if not image_urls:

        # Examiner le contenu de la page source.
        page_text = soup.get_text(" ", strip=True)
        links = soup.find_all("a", href=True)

        # Identifier les liens non vides.
        valid_links = [
            link["href"]
            for link in links
            if link["href"].strip()
        ]

        # Reconnaitre la structure d'une page FIgLib vide.
        if (
            "MP4 summary for" in page_text
            and "Available files:" in page_text
            and not valid_links
            and not soup.find_all(["img", "video", "source"])
        ):
            raise EmptySequenceError(
                "Aucun fichier JPG ou MP4 disponible "
                "dans la page source"
            )

        # Ne pas exclure une structure HTML inconnue.
        raise ValueError(
            f"Aucune image JPG trouvee : {sequence_url}"
        )

    # Retourner les URL triees et sans doublons.
    return sorted(image_urls)



class EmptySequenceError(ValueError):
    """
    Exception levee lorsqu'une page FIgLib est confirmee vide.

    Permet de distinguer une sequence vide des erreurs HTTP,
    des erreurs reseau et des structures HTML inattendues.
    """

    pass
