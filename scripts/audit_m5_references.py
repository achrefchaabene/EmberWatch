"""Audit existing M5 evidence without promoting candidate/model outputs to truth."""
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geospatial.hpwren import angles,pixel_to_ray
from src.geospatial.geolocation import bearing_error
from src.geospatial.hpwren_terrain import bearing_to


def main():
    folder=ROOT/'artifacts/hpwren';out=ROOT/'artifacts/m5_reference_review'
    out.mkdir(exist_ok=True)
    profile=json.loads((folder/'boucher_hill_north_profile.json').read_text())
    image=json.loads((folder/'image_manifest.json').read_text())
    terrain=json.loads((folder/'terrain_case.json').read_text())
    photo=folder/'boucher_hill_north.jpg'
    with Image.open(photo) as im:dimensions=list(im.size)
    checks={'image_sha256_matches':hashlib.sha256(photo.read_bytes()).hexdigest()==image['sha256'],
        'image_dimensions_match':dimensions==[image['width'],image['height']],
        'camera_id_consistent':len({profile['camera_id'],image['camera_id'],terrain['camera_id']})==1,
        'calibration_date_matches_archive_date':profile['published_calibration']['calibration_date']==image['archive_block_date']}
    source_checks={}
    for name,digest in profile['sha256'].items():
        path=folder/name
        source_checks[name]={'present':path.exists(),'sha256_matches':hashlib.sha256(path.read_bytes()).hexdigest()==digest if path.exists() else None}
    candidates=[]
    for c in terrain.get('provisional_correspondences',[]):
        x,y=c['pixel_x'],c['pixel_y'];u=c['pixel_uncertainty_px']
        reference=bearing_to(profile['latitude'],profile['longitude'],c['latitude'],c['longitude'])
        center=angles(pixel_to_ray([x,y],image['width'],image['height'],profile))['azimuth_degrees']
        bearings=[angles(pixel_to_ray([x+dx,y+dy],image['width'],image['height'],profile))['azimuth_degrees']
                  for dx in np.linspace(-u,u,41) for dy in np.linspace(-u,u,41)]
        residuals=[bearing_error(v,reference) for v in bearings]
        offsets=[(v-center+180)%360-180 for v in bearings]
        candidates.append({'name':c['name'],'pixel':[x,y],'coordinate_source':c['coordinate_source'],
            'reference_method':'initial great-circle azimuth from published candidate coordinates',
            'candidate_reference_bearing_degrees':reference,'predicted_center_bearing_degrees':center,
            'candidate_center_residual_degrees':bearing_error(center,reference),
            'pixel_box_half_width_px':u,'sampled_pixel_positions':len(bearings),
            'sampled_bearing_offset_degrees':[min(offsets),max(offsets)],
            'sampled_candidate_residual_range_degrees':[min(residuals),max(residuals)],
            'accepted_for_accuracy':False,
            'exclusion_reasons':['Landmark identity and pixel not independently confirmed',
                'Coordinate and camera-position uncertainties not quantified',
                'Camera historical pose applicability not independently established',
                'Sampling is sensitivity only, not a confidence interval or acceptance test']})
    result={'date':'2026-12-15','camera_id':image['camera_id'],
        'capture_timestamp_utc':image['capture_timestamp_utc_from_archive_filename'],
        'integrity_checks':checks,'source_snapshot_checks':source_checks,
        'accepted_angular_references':terrain['accepted_reference_count'],
        'accepted_ground_reference_count':0,
        'ground_reference_basis':'No independently located targets supplied; terrain intersections are predictions',
        'field_validated':False,'criterion_2_degrees_status':'not_established',
        'historical_calibration_applicability_verified':image['calibration_historical_applicability_verified'],
        'candidate_sensitivity':candidates,
        'mounting_height':{'value_raw':profile['camera_agl_raw'],'assumed_unit':'metres',
                           'independently_verified':False},
        'calibration_source_note':'HPWREN guide describes star-position-based alignment; this is not our held-out accuracy evidence',
        'guide_url':'https://www.hpwren.ucsd.edu/cameras/help.html'}
    assert all(checks.values()),'Existing image/calibration metadata integrity failed'
    assert all(v['sha256_matches'] is not False for v in source_checks.values())
    (out/'audit.json').write_text(json.dumps(result,indent=2,allow_nan=False))
    # Empty, distinct templates: never prefill candidate guesses as accepted truth.
    schemas={
        'angular_references_template.csv':['reference_id','camera_id','image_timestamp_utc','pixel_x','pixel_y',
            'reference_bearing_degrees','reference_source','reference_coordinate_uncertainty_m',
            'pixel_uncertainty_px','used_for_pose_fitting','independent_reviewer','review_status',
            'calibration_applicability_source','reference_bearing_uncertainty_degrees','bearing_frame','reference_method'],
        'ground_references_template.csv':['reference_id','camera_id','image_timestamp_utc','pixel_x','pixel_y',
            'reference_latitude','reference_longitude','reference_source','reference_uncertainty_m',
            'ground_contact_confirmed','used_for_pose_fitting','independent_reviewer','review_status',
            'calibration_applicability_source','pixel_uncertainty_px','coordinate_crs','camera_height_source']}
    for name,fields in schemas.items():
        with (out/name).open('w',newline='',encoding='utf-8') as handle:csv.writer(handle).writerow(fields)
    text='''# M5 — Audit des références disponibles / مراجعة مراجع الاختبار

Audit du 15 décembre 2026. Caméra `bh-n-mobo-c`, image originale 3072 × 2048,
capture du 5 octobre 2026 à 20:30:04 UTC. Image, dimensions, identité caméra et
date de calibration vérifiées contre les fichiers préservés. Les snapshots
sources présents ont les SHA-256 attendus. Une égalité de date ne vérifie pas
à elle seule la pose historique ni une modification du montage pendant la journée.

## Conclusion

Zéro référence angulaire acceptée, zéro cible terrain indépendante fournie.
Le critère ≤2° reste non établi. Les coordonnées calculées avec le DEM sont
des prédictions conditionnelles ; elles ne sont pas de la vérité terrain.

عنا صورة وكاميرا ومعايرة وحسابات تخدم. ما عناش توّة نقاط اختبار مستقلّة مؤكّدة
باش نثبتوا الدقّة على الواقع. نجاح الاختبارات البرمجية موش قياس ميداني.

## Seul candidat existant

'''
    for c in candidates:
        text+=('%s : pixel %s, résidu central hypothétique %.4f°. En faisant varier le pixel de ±%d px sur une grille de %d positions, '
               'la variation d’azimut relative au centre va de %.4f° à %.4f° ; le résidu candidat va de %.4f° à %.4f°. '
               'Aucun de ces nombres ne constitue une mesure d’exactitude acceptée.\n\n'%(
            c['name'],c['pixel'],c['candidate_center_residual_degrees'],c['pixel_box_half_width_px'],c['sampled_pixel_positions'],
            *c['sampled_bearing_offset_degrees'],*c['sampled_candidate_residual_range_degrees']))
    text+='''Le pic San Jacinto est à environ 58 km : il peut servir de candidat d’azimut,
mais dépasse le domaine de 10 km du solveur de position terrain. Les landmarks
HPWREN ne sont pas automatiquement des références indépendantes de la calibration.
Le [guide HPWREN](https://www.hpwren.ucsd.edu/cameras/help.html) décrit un alignement
basé sur les étoiles ; il ne fournit pas notre score indépendant ≤2°.

## Ce qui est prêt

Deux CSV vides séparent références angulaires et positions terrain. Conserver
les coordonnées pixels dans l’image originale, le timestamp exact, la provenance,
l’incertitude, le statut de revue et l’usage éventuel pour ajuster la pose.
Ne jamais injecter automatiquement le candidat dans les CSV d’évaluation.

## Procédure indépendante

1. Un relecteur confirme des repères visibles et leurs coordonnées depuis une
   source indépendante ; il annote les pixels sans utiliser la projection du
   modèle pour les choisir. Documenter aussi l’incertitude de position caméra.
2. Séparer les repères de réglage et de test. Garder les références test hors
   de tout ajustement yaw/pitch/roll/lentille ; figer calibration et seuil avant mesure.
3. Vérifier la date de validité de la pose, la hauteur du montage et les unités.
   L’AGL=35 actuellement interprétée en mètres reste une hypothèse non confirmée.
4. Calculer l’azimut de référence depuis les coordonnées indépendantes, en indiquant
   la méthode géodésique. Le résidu candidat de cet audit emploie une sphère et
   ne doit pas être confondu avec une mesure géodésique certifiée.
5. Avant exécution, revoir les sources et déclarations. Le statut requis est
   `reviewed_independent`, avec `used_for_pose_fitting=false`, relecteur, preuve
   d'applicabilité de pose et incertitudes renseignés. Pour les azimuts, préciser
   `bearing_frame=true_north` et la méthode. Pour le terrain, coordonnées EPSG:4326,
   contact au sol confirmé et source de hauteur caméra sont requis. Les scripts
   vérifient les déclarations ; ils ne certifient pas leur vérité et ne propagent
   pas automatiquement ces incertitudes dans un critère de certification.
6. Évaluer les azimuts via `scripts/evaluate_hpwren_bearings.py` et les positions
   via `scripts/evaluate_m5_ground.py`. Conserver erreurs par point, maximum,
   proportion ≤2°, médiane/p90 en mètres et échecs d’intersection. Les scripts
   actuels ne modélisent pas automatiquement l’incertitude des références.

Exemple après revue et remplissage, depuis la racine du projet :

```powershell
python scripts/evaluate_hpwren_bearings.py --references artifacts/m5_reference_review/angular_references_template.csv --output artifacts/m5_reference_review/angular_evaluation.json
python scripts/evaluate_m5_ground.py --references artifacts/m5_reference_review/ground_references_template.csv --output artifacts/m5_reference_review/ground_evaluation.json
```

Les CSV livrés sont vides : ces commandes doivent refuser de produire un score
avant réception des références. Ce refus est attendu, pas une évaluation ratée.

## Compatibilité avec la détection de Mouhib

Une box seule ne ferme pas le test M5 : caméra, calibration applicable, taille
originale, timestamp et base de fumée explicitement revue sont nécessaires.
Une image D-Fire sans pose/GPS ne peut pas réutiliser la pose HPWREN. Une sortie
réelle compatible permet de tester la chaîne ; la vérité terrain reste une preuve séparée.
'''
    (ROOT/'docs/M5_REFERENCE_AUDIT.md').write_text(text,encoding='utf-8')
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
