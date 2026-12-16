# Proposition de liaison detection vers M5

Le service local `POST /api/v1/m5/geolocate` relie une détection fournie par Role A
à une direction et une position terrain conditionnelle pour Role B. La page
`/m5-alert` permet une revue manuelle du JSON et dessine le polygone de sensibilité
dans une vue locale longitude/latitude. Ce dessin n'est pas un fond cartographique.
Le contrat reste une proposition, pas un schéma approuvé par les collègues.

## Exemple réel reçu le 16 décembre 2026

La version locale accepte désormais directement le JSON v1 de Role A au même
POST, sans mapping manuel par l'utilisateur. Le mapping central est dans
`src/geospatial/detection_handoff.py`. La réponse ajoute `source_detection`
inchangé et `source_detection_preserved=true`, avec le statut humain séparé.
La page `/m5-alert` propose un bouton de chargement de l'exemple et de son image.
Cette compatibilité implémentée ne constitue pas un accord sur le contrat commun.

Mouhib a fourni une capture Fairview du 5 septembre 2022 (3072×2048), un JSON
détection v1 et les scores de 80 frames. L'adaptateur de revue mappe
`t_first_detection → timestamp`, `image_width/image_height → image_size` et
`smoke_base_px → smoke_base_pixel`, sans modifier le JSON source.
`tiles=[62,63]` référence une grille fixe de contexte ; cela ne prouve pas une
inférence tuilée, explicitement absente dans cet exemple.

Le paquet réel est utilisable pour le **transport de détection et une direction
hypothétique**, pas pour une position terrain : le point de base est une
heuristique au bord de la crête, non un contact feu-sol confirmé ; la calibration
2026 n'est pas vérifiée pour 2022. Le JSON normalisé exige
`location_policy: bearing_only`, `ground_contact_verified: false` et
`calibration_applicability_verified: false`. Le service retourne alors avant
tout accès au DEM, avec `location: null` et sans polygone.

Ces restrictions explicites bloquent aussi une demande `conditional_ground`.
Une valeur inconnue de `location_policy` est rejetée. Les anciennes fixtures
sans ces restrictions restent des calculs conditionnels non validés, pas des
preuves de contact sol ou d'applicabilité. `detection_status` conserve
`PENDING_CONFIRMATION` ; ne pas confondre ce statut humain avec `status` M5.

Revue reproductible : `scripts/review_mouhib_m5_example.py`. Sorties et exemple
d'enveloppe additive pour Ghofrane : `artifacts/m5_mouhib_fairview_20261216`.
La sérialisation du modèle `Alert` v1 de Role A ignore par défaut des champs
supplémentaires ; convenir explicitement du transport des extensions M5 avant
de les faire passer par cette sérialisation. Le contrat partagé n'est pas
automatiquement modifié par l'enveloppe proposée.

## Entrées

- `camera_id` : `bh-n-mobo-c`, seule calibration publiée disponible dans ce cas.
- `image_size` : `[3072,2048]`, dimensions originales ; les boxes de tiles doivent
  être remises dans ce repère par Role A.
- `timestamp` : ISO 8601 avec fuseau ; aucune validation automatique d'applicabilité
  de la calibration à une autre capture n'est revendiquée.
- `box` : `[x1,y1,x2,y2]` finie, non dégénérée, dans l'image.
- `smoke_base_pixel` : point explicitement fourni dans la box. Le service n'invente
  ni la base du panache ni une localisation à partir du sommet de la fumée.
- `alert_id` facultatif et paramètres `sensitivity` facultatifs : yaw en degrés,
  pitch en degrés et hauteur en mètres. Valeurs par défaut 1°, 0,5° et 5 m.

L'exemple `artifacts/role_c_completion/synthetic_detection.json` est un test logiciel
de coordonnées. Il ne correspond pas à une fumée identifiée dans l'image HPWREN.
Il ne doit pas être présenté comme une alerte réelle de Mouhib.

## Sorties et limites

Direction ENU et azimut/élévation ; position WGS84 si une intersection locale
existe ; `approximate: true`, `field_validated: false`. Le calcul dépend d'un
DEM local Skadi et d'une hauteur AGL interprétée en mètres, non vérifiée.
Portée limitée à 10 km ; courbure et réfraction ignorées.

`uncertainty.geometry` est une enveloppe convexe de 27 perturbations sous bornes
supposées. `kind` indique `sampled_sensitivity_envelope_not_confidence_region`,
`confidence_level` est null et le CRS est EPSG:4326. Ce n'est pas une ellipse
statistique ni une garantie de couverture. Si une perturbation n'intersecte pas
le terrain, aucune enveloppe finie complète n'est affichée. Sans DEM exploitable,
le service conserve la direction avec `status: bearing_only`.

La chaîne boîte fournie → service M5 → affichage local a été testée avec une
fixture synthétique et le DEM réel. Une véritable sortie Role A a maintenant
été reçue et vérifiée via TestClient en mode bearing-only. L'applicabilité de
pose, le contact sol et l'intégration dans le dashboard final restent ouverts.

## Références indépendantes

Le critère ≤2° n'est pas établi. Utiliser `scripts/evaluate_hpwren_bearings.py`
avec des repères indépendants revus. Pour les positions connues,
`scripts/evaluate_m5_ground.py` calcule médiane et percentile 90, en conservant
les échecs d'intersection et la provenance fournie. Le script ne certifie pas
l'indépendance des références. Les fichiers CSV vides de référence ne sont pas
des résultats ; ne pas recopier les sorties du modèle comme vérité terrain.
