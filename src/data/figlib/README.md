# EmberWatch - FIgLib Data Ingestion

## 1. Presentation

Module M1 - Role B.

Ce module assure la collecte, la validation et la preparation
des sequences d'images FIgLib pour EmberWatch.

Il est destine aux modules de detection de fumee (M2),
d'analyse temporelle (M3), de reduction des fausses alertes
(M4) et d'integration du dashboard (M7).

## 2. Source des donnees

Dataset : Fire Ignition Library (FIgLib)
Producteur : HPWREN / University of California San Diego

Page officielle :
https://www.hpwren.ucsd.edu/FIgLib/

Index des sequences :
https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/index.html

Index des archives :
https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/index.html

Les conditions de licence et d'attribution doivent etre
verifiees avant toute redistribution des donnees.

## 3. Installation

Environnement teste : Python 3.11.9.

Depuis la racine du repository :

    python -m pip install -r requirements-figlib.txt

Les dependances principales sont :

- pandas
- Pillow
- requests
- beautifulsoup4
- tqdm

## 4. Architecture

    src/data/figlib/
        downloader.py
        inventory.py
        archive_downloader.py
        download_report.py
        batch_download.py
        metadata.py
        manifest.py
        split.py
        fire_split.py
        README.md

### Responsabilites des modules

| Module | Responsabilite |
|---|---|
| downloader.py | Decouverte des sequences et images |
| inventory.py | Construction de l'inventaire |
| archive_downloader.py | Telechargement, extraction et reprise |
| download_report.py | Persistance atomique du rapport CSV |
| batch_download.py | Orchestration du traitement global |
| metadata.py | Extraction des metadonnees temporelles |
| manifest.py | Construction du manifest des images |
| split.py | Separation par sequence |
| fire_split.py | Separation par identifiant d'incendie |

## 5. Organisation des donnees

    data/
        raw/
            figlib/
                sequence_id/
                    timestamp_relative.jpg
            figlib_archives/
                sequence_id.tgz
        processed/
            figlib/
                sequence_inventory.csv
                download_report.csv
                dataset_manifest.csv

Les donnees brutes et traitees ne sont pas versionnees
dans Git.

## 6. Utilisation

Executer les commandes depuis la racine du repository.

### 6.1 Construction de l'inventaire

    python -m src.data.figlib.inventory

Cette operation consulte les pages officielles FIgLib.
Elle peut prendre plusieurs minutes.

### 6.2 Simulation sans telechargement

    python -m src.data.figlib.batch_download --dry-run

### 6.3 Telechargement pilote

    python -m src.data.figlib.batch_download --limit 3

### 6.4 Telechargement global

    python -m src.data.figlib.batch_download

Le pipeline verifie les ressources disque avant traitement.

Configuration actuelle sous Windows :

- 60 GiB libres sur le disque de travail avant un batch global.
- 5 GiB libres au minimum pendant le traitement.
- 15 GiB libres sur le disque systeme C.

Ces seuils sont des choix preventifs du projet.

## 7. Reprise automatique

Le pipeline determine automatiquement l'action necessaire.

| Action | Description |
|---|---|
| skip_complete | Ignorer une sequence complete |
| download_extract | Telecharger et extraire |
| extract_existing_archive | Extraire une archive locale |
| download_repair | Telecharger et completer |
| repair_from_archive | Completer depuis une archive locale |
| manual_review | Signaler une anomalie sans modification |

Les images existantes ne sont pas ecrasees.

## 8. Validation et securite

Le pipeline comprend :

- Verification des reponses HTTP.
- Retry avec delai progressif.
- Prise en compte de Retry-After.
- Telechargement dans un fichier temporaire.
- Calcul SHA256 local des archives.
- Verification de l'integrite GZIP.
- Protection contre les chemins TAR dangereux.
- Limitation des tailles et du nombre de membres.
- Verification des fichiers JPEG.
- Comparaison avec les noms attendus.
- Preservation des images existantes.
- Rapport CSV apres chaque sequence.

Le SHA256 local ne constitue pas une verification
par rapport a une empreinte officielle du producteur.

## 9. Tests automatises

    python -m unittest tests.test_download_report tests.test_archive_downloader tests.test_batch_download -v

Resultats obtenus pendant le developpement :

| Suite | Tests reussis |
|---|---:|
| Reporting CSV | 9/9 |
| Archives et reprise | 17/17 |
| Batch global | 10/10 |
| Total | 36/36 |

Ces tests utilisent des donnees synthetiques et des
simulations reseau.

## 10. Etat de l'inventaire

Snapshot de developpement :

| Indicateur | Valeur |
|---|---:|
| Sequences recensees | 528 |
| Sequences exploitables | 527 |
| Page sans fichier disponible | 1 |
| Archives identifiees | 529 |
| Images recensees | 40554 |
| Sequences locales completes | 2 |
| Images locales validees | 162 |

Les 40554 images correspondent aux liens JPEG recenses,
et non aux fichiers deja telecharges.

Les deux sequences pilotes validees sont :

- 20160604_FIRE_rm-n-mobo-c
- 20210113_Borderfire_pi-s-mobo-c

## 11. Separation des donnees

Deux strategies sont implementees :

- Separation par sequence.
- Separation par identifiant d'incendie.

La separation finale doit utiliser des identifiants
d'incendie fiables pour eviter les fuites entre cameras
observant un meme evenement.

Les fonctions de separation sont testees sur des donnees
de test, mais le split final FIgLib reste a construire.

## 12. Limitations et travaux restants

- Telechargement complet du dataset non termine.
- Fallback par telechargement JPEG individuel non implemente.
- Deux archives particulieres restent a examiner.
- Couverture persistante des tests HTTP et retry partielle.
- Gestion des fichiers .part interrompus a renforcer.
- Controle disque actuellement specifique a Windows.
- Compatibilite des dependances avec tout EmberWatch a verifier.
- Identifiants d'incendie reels a valider.
- Annotations officielles a identifier et integrer.
- Manifest final et splits reels a produire.
- Les temps relatifs ne constituent pas des annotations
  fiables de presence ou absence de fumee.

Le module M1 est en cours de finalisation.
## Official FIgLib annotations

### Official sources

- Dataset: https://www.hpwren.ucsd.edu/FIgLib/
- CSV: https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Miscellaneous/Labels/HPWREN-BB/CSV/index.html
- VOC XML: https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Miscellaneous/Labels/HPWREN-BB/VOC/index.html

### Annotation loader

The `annotations.py` module provides `parse_annotation_csv`
to normalize official bounding-box annotations.

Validation includes:

- Expected CSV columns.
- Sequence identifiers and image filenames.
- Missing and invalid coordinates.
- Bounding-box geometry.
- Duplicate annotations.
- Deterministic temporal sorting.

### Validation results

- 9 official CSV files.
- 309 distinct annotated images.
- 309 matching VOC XML files.
- 309 bounding boxes with consistent CSV/XML coordinates.
- Official object class: `fire`.
- 41 bounding boxes checked against local image dimensions.
- Zero errors during the CSV/XML consistency audit.
- 12 annotation unit tests passed.
- 48 cumulative tests across the four automated test suites.

XML URLs containing a literal plus sign must encode it
as `%2B` to avoid the observed HTTP 403 response.

### Local generated datasets

Files are stored under `data/processed/figlib/`.

| File | Content |
|---|---|
| dataset_manifest.csv | 162 local images |
| official_annotations.csv | 309 official bounding boxes |
| dataset_manifest_annotated.csv | 162 images with annotation metadata |

The enriched manifest preserves all original image metadata
and adds bounding-box coordinates, source URLs, official
class, annotation status and smoke-label fields.

Local annotation distribution:

- 41 images with official bounding boxes.
- 121 images without official bounding boxes.
- 162 unknown smoke-presence labels.
- Zero duplicate image identifiers.

### Scientific limitations

The official class `fire` is preserved without automatically
mapping it to `smoke`.

Missing bounding boxes do not establish smoke absence.
Temporal offsets are not verified smoke-presence labels.

The remaining 268 annotated images are not available locally.
Their coordinates were checked against XML-declared dimensions,
not against actual local image files.

The normalized export relies on the preceding XML audit.
Source immutability between audit and export was not verified.

The audit, export and manifest integration were executed
as standalone scripts. Reusable pipeline integration remains
to be implemented.

Full dataset acquisition remains blocked by insufficient
system-drive free space.

Fire identifiers and final leakage-free dataset splits
remain pending.

Generated datasets are excluded from Git.
Dataset redistribution rights require further verification.

Source attribution: HPWREN, University of California San Diego.
https://www.hpwren.ucsd.edu/

### Annotation tests

```bash
python -m unittest tests.test_annotations -v
```
