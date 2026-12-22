# Références USGS pour le test M5

Ouvrir `comparison.html` dans un navigateur : cartes USGS, image originale,
trois candidats et annotation des pixels avec export CSV de brouillon.
Tout fonctionne sans connexion après téléchargement de cette archive.

Les noms et coordonnées viennent du service officiel USGS GNIS, couche Landforms,
requête conservée dans gnis_query.json. GNIS fournit NAD83 (EPSG:4269).
La caméra HPWREN n'a pas de datum/incertitude indépendamment confirmé : les
azimuts sont ici de grands cercles approximatifs sur les valeurs publiées.
Ne pas interpréter les décimales comme une précision mesurée.

## Candidats récupérés

- San Jacinto Peak — GNIS 248862 : 33.8147968, -116.6795148 ; azimut approx. 22.531° ; distance 57.83 km. https://edits.nationalmap.gov/apps/gaz-domestic/public/gaz-record/248862
- Morgan Hill — GNIS 1661061 : 33.3698403, -116.9225600 ; azimut approx. 355.688° ; distance 3.93 km. https://edits.nationalmap.gov/apps/gaz-domestic/public/gaz-record/1661061
- Gordon Point — GNIS 271368 : 33.3663459, -116.9195021 ; azimut approx. 359.816° ; distance 3.53 km. https://edits.nationalmap.gov/apps/gaz-domestic/public/gaz-record/271368

Morgan Hill et Gordon Point sont deux sommets rapprochés en azimut : un sommet
apparent peut masquer un autre. Aucune identité de pic n'est certifiée dans
la photographie par cette application. San Jacinto est hors du solveur 10 km.
Doane Valley (multipoint), Palomar Mountain (ridge) et Boucher Hill (site caméra)
sont conservés dans la réponse source, mais exclus des trois cibles proposées.

## Procédure de test

1. Un relecteur identifie et annote les sommets visibles sans projection modèle.
2. Un second contrôle identité, source, précision des coordonnées et des pixels,
   absence d'emploi dans l'ajustement de pose et validité historique de la calibration.
3. L'export reste `pending_independent_review`, avec `used_for_pose_fitting=unknown`.
   Il ne doit pas être passé directement comme preuve validée au script d'erreur.
4. Après revue des hypothèses géodésiques et des incertitudes, garder les points
   test hors calibration. Le script exige review_status=reviewed_independent,
   used_for_pose_fitting=false, identité caméra/timestamp, relecteur, provenance
   d’applicabilité de calibration et incertitudes. Pour l’azimut, renseigner
   bearing_frame=true_north et la méthode ; les valeurs draft restent bloquées.
   Les métriques restent nominales, sans propagation d’incertitude ni certification.
   Puis utiliser evaluate_hpwren_bearings.py. Archiver les
   pixels choisis avant de lire les erreurs ; ne pas déplacer les annotations
   pour améliorer le score. Le script actuel ne certifie pas l'indépendance.

Accepted reference count = 0 ; field_validated = false. Les données officielles
ferment la recherche de coordonnées de ces candidats, pas la validation des appariements.
Les cartes ne garantissent pas la visibilité, ni l'absence d'occlusion.

Sources de méthode : https://www.usgs.gov/us-board-on-geographic-names/what-geographic-names-information-system-gnis
et https://carto.nationalmap.gov/arcgis/rest/services/geonames/MapServer/5 .
GNIS situe les sommets au point haut, mais les vallées à leur embouchure :
ne pas confondre le nom d'une vallée et un pixel précis au centre du paysage.
