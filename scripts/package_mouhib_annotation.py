"""Prepare a staged annotation task, keeping prior proposal out of the first view."""
import csv
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]

def main():
    out=ROOT/'artifacts/m5_mouhib_annotation';out.mkdir(exist_ok=True)
    source=ROOT/'artifacts/m5_usgs_review'
    image=json.loads((ROOT/'artifacts/hpwren/image_manifest.json').read_text())
    refs=json.loads((source/'official_candidates.json').read_text())['references']
    first=out/'01_ANNOTER_EN_PREMIER';first.mkdir(exist_ok=True)
    second=out/'02_COMPARER_APRES_EXPORT';second.mkdir(exist_ok=True)
    technical=out/'03_METADATA_ET_FORMATS';technical.mkdir(exist_ok=True)
    for original,destination in [
        (source/'comparison.html',first/'comparison.html'),
        (ROOT/'artifacts/hpwren/boucher_hill_north.jpg',first/'image_originale_3072x2048.jpg'),
        (source/'official_candidates.csv',first/'references_USGS.csv'),
        (source/'gnis_query.json',first/'reponse_GNIS_officielle.json'),
        (source/'source_manifest.json',technical/'provenance_sources.json'),
        (ROOT/'artifacts/hpwren/image_manifest.json',technical/'image_manifest.json'),
        (ROOT/'artifacts/hpwren/boucher_hill_north_profile.json',technical/'calibration_publiee_non_validee_terrain.json'),
        (source/'assistant_visual_annotation_DRAFT.csv',second/'proposition_assistant_NON_VALIDEE.csv'),
        (ROOT/'artifacts/m5_reference_review/angular_references_template.csv',technical/'format_evaluation_angulaire_APRES_REVUE.csv'),
        (ROOT/'artifacts/m5_reference_review/ground_references_template.csv',technical/'format_evaluation_terrain_APRES_REVUE.csv')]:
        shutil.copyfile(original,destination)
    assert hashlib.sha256((first/'image_originale_3072x2048.jpg').read_bytes()).hexdigest()==image['sha256']
    # No proposed pixels or residuals are loaded into the first-stage interface.
    page=(first/'comparison.html').read_text(encoding='utf-8')
    assert 'const marks={};' in page
    assert 'const marks={"248862"' not in page
    fields=['gnis_id','landmark_name','pixel_x','pixel_y','pixel_uncertainty_px',
        'identity_confirmed','visibility_status','identity_evidence_source','independent_reviewer',
        'saw_assistant_proposal_before_annotation','used_model_projection_to_choose_pixel',
        'used_for_pose_fitting','notes']
    with (first/'fiche_revue_a_remplir.csv').open('w',encoding='utf-8-sig',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=fields);writer.writeheader()
        for r in refs:writer.writerow({'gnis_id':r['gnis_id'],'landmark_name':r['name']})
    instructions='''# Mouhib — annotation de repères M5

## Travail demandé

Identifier les sommets réellement visibles dans une image HPWREN et annoter
leurs pixels. Il ne s'agit pas d'annoter des boîtes de fumée, de réentraîner un
modèle, de modifier la calibration, ni de certifier la précision ≤2°.

Caméra : bh-n-mobo-c, Boucher Hill North. Image originale 3072 × 2048,
5 octobre 2026 à 20:30:04 UTC (13:30:04 PDT affiché sur l'image).

Trois candidats officiels GNIS sont fournis : San Jacinto Peak (248862),
Morgan Hill (1661061) et Gordon Point (271368). Leur présence dans le catalogue
ne garantit pas leur visibilité ni leur identité dans la photo.

## 1. Annoter avant de consulter la proposition

Ouvrir uniquement `01_ANNOTER_EN_PREMIER/comparison.html` dans Chrome ou Edge.
La page est autonome et fonctionne hors ligne : deux cartes USGS, références
avec liens officiels et image originale. Aucune annotation précédente ni
projection du modèle n'est superposée.

Choisir le sommet dans la liste, puis cliquer le point identifiable dans l'image.
L'outil convertit le clic vers les pixels originaux, même si la photo est affichée
plus petite. Saisir le nom du relecteur et exporter le CSV. Pour mieux examiner
la crête, ouvrir aussi le JPEG original à pleine résolution ou zoomer le navigateur.

Ne pas forcer une annotation : pour un sommet ambigu, masqué ou non visible,
ne pas cliquer au hasard ; renseigner la raison dans la fiche de revue.
Morgan Hill et Gordon Point sont proches en direction et peuvent être occultés.
San Jacinto est à environ 58 km : pertinent pour un candidat d'azimut, hors
du domaine de 10 km de notre solveur de position terrain.

Compléter `fiche_revue_a_remplir.csv`, une ligne par candidat : pixel si trouvé,
incertitude de pointage estimée, identité oui/non/incertaine, visibilité,
source ou méthode d'identification, nom du relecteur et notes. Ne pas estimer
une incertitude géographique ou confirmer une pose sans preuve disponible.

Les champs de revue doivent décrire ce qui a été réellement fait : indiquer
si la proposition de l'assistant a été vue avant l'annotation ou si une
projection du modèle a guidé le pointage. La revue n'est pas automatiquement
indépendante au seul motif qu'une autre personne a cliqué.

## 2. Figer, puis comparer

Conserver le premier CSV exporté avant toute comparaison. Ensuite seulement,
ouvrir `02_COMPARER_APRES_EXPORT/proposition_assistant_NON_VALIDEE.csv`.
Il contient une unique proposition non confirmée de l'assistant. Elle peut
être corrigée ou rejetée, mais le premier pointage doit être conservé.
Ne pas déplacer les pixels pour obtenir une erreur angulaire plus petite.

Si la proposition était déjà connue avant la première annotation, le signaler
dans la fiche ; nous garderons la revue comme corroboration, sans inventer
un protocole aveugle ou une indépendance qui n'existe pas.

## 3. Retour attendu à Achref

Renvoyer :
1. Le premier CSV exporté, nommé par exemple `M5_Mouhib_annotations_initiales.csv`.
2. La fiche de revue complétée pour les trois sommets, même non identifiés.
3. Une capture annotée si utile, et les liens justifiant les identifications.
4. Si correction après consultation de la proposition : un second CSV distinct
   et l'explication de la correction, sans écraser le premier.

Les colonnes review_status de l'export restent pending_independent_review.
Le CSV est un brouillon. Ne pas changer simplement le statut pour faire passer
le programme de métriques : calibration applicable, incertitudes, datums et
séparation réglage/test restent à contrôler avant une évaluation formelle.

## Données et limites

Sources : USGS GNIS pour les coordonnées NAD83 ; USGS The National Map pour
les fonds topographiques ; HPWREN/UC San Diego pour l'image et la calibration
publiée. Les cartes et l'image sont préservées dans la page et les réponses
officielles/manifestes sont joints. Garder les attributions en cas de réutilisation.

Les directions du tableau sont approximatives : le datum et l'incertitude du
site caméra ne sont pas vérifiés indépendamment. Des coordonnées GNIS officielles
ne sont pas des coordonnées de feu au sol ni une précision mesurée de caméra.
Aucune référence terrain de feu n'est incluse. Les formats formels figurent dans
03_METADATA_ET_FORMATS à titre de documentation ; ne pas fabriquer les champs manquants.

بالتونسي: المطلوب تحديد القمم اللي تظهر بوضوح في الصورة والنقر عليها،
موش تحسين السكور. إذا ما عرفتش قمّة بثقة، خلّيها بلا نقطة وفسّر السبب.
صدّر اختيارك الأوّل قبل ما تشوف اقتراح المساعد، وابعث الملف والـfiche لأشرف.
'''
    (out/'LIRE_EN_PREMIER.md').write_text(instructions,encoding='utf-8')
    (second/'LIRE_AVANT_OUVERTURE.txt').write_text(
        'Ouvrir la proposition uniquement après avoir sauvegardé le pointage initial.\n'
        'Cette proposition est provisoire et ne constitue pas une vérité terrain.\n'
        'Ne pas ajuster les pixels pour améliorer un score.\n',encoding='utf-8')
    (out/'INDEX.txt').write_text(
        '1. Lire LIRE_EN_PREMIER.md\n2. Ouvrir 01_ANNOTER_EN_PREMIER/comparison.html\n'
        '3. Annoter/exporter et remplir la fiche de revue\n'
        '4. Consulter 02_COMPARER_APRES_EXPORT seulement après sauvegarde\n'
        '5. Retourner les CSV et les commentaires à Achref\n',encoding='utf-8')
    (first/'README.md').write_text(
        '# Phase 1 : annotation initiale\n\nLire ../LIRE_EN_PREMIER.md puis ouvrir comparison.html.\n'
        'La réponse GNIS brute est reponse_GNIS_officielle.json ; les références sont dans references_USGS.csv.\n'
        'Exporter avant de consulter le dossier 02 ; remplir fiche_revue_a_remplir.csv.\n'
        'Aucun appariement ni score n’est validé dans cette étape.\n',encoding='utf-8')
    files=sorted(p for p in out.rglob('*') if p.is_file() and p.name!='checksums.json')
    hashes={p.relative_to(out).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    (out/'checksums.json').write_text(json.dumps(hashes,indent=2))
    target=ROOT/'artifacts/EmberWatch_M5_Annotation_Pour_Mouhib.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
        for p in files:z.write(p,p.relative_to(out).as_posix())
        z.write(out/'checksums.json','checksums.json')
    with zipfile.ZipFile(target) as z:
        assert z.testzip() is None
        for name,digest in hashes.items():assert hashlib.sha256(z.read(name)).hexdigest()==digest
    print(json.dumps({'package':str(target),'bytes':target.stat().st_size,'files':len(files)+1}))

if __name__=='__main__':main()
