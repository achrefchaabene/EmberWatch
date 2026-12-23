# EmberWatch — Audit d'intégration Role B / Role C

## 1. Identification

- Projet : EmberWatch
- Responsable de l'audit : Ghofrane Maaoui — Role B
- Fournisseur des livrables : Achref Chaabene — Role C
- Date de l'audit : 18/12/2026
- Branche : role-b
- Commit de référence Role B : 14327e8
- Régression globale Role B : 1264 tests réussis
- Statut : audit d'intégration en cours

L'objectif est de préparer l'intégration des modules M5
et M6 dans la plateforme commune EmberWatch, tout en
préservant la provenance, les contrats et les limites
scientifiques des résultats transmis.

## 2. Livraison examinée

Archive :

EmberWatch_Role_C_READY_20261216.zip

Taille : 50 587 269 octets

SHA-256 relevé localement lors de la réception :

7c8a3a39b66e3e8fd762a0cf9eb3a3e7c53c23437320b2546366e342477be140

Contrôle CRC de l'archive : PASS.

Une extraction sélective a été réalisée dans un
répertoire externe au dépôt Git.

- Fichiers extraits : 46
- Volume extrait : 1,58 MiB
- Code du projet modifié : NON
- Données originales modifiées : NON
- Réentraînement effectué : NON

## 3. Audit d'intégrité

Le fichier inventory.json fourni par Role C contient
210 références documentant les chemins, tailles et
empreintes SHA-256 des fichiers de la livraison.

Résultat sur le sous-ensemble extrait :

| Contrôle | Résultat |
|---|---:|
| Fichiers extraits | 46 |
| Fichiers conformes au registre | 44 |
| Empreintes incorrectes | 0 |
| Fichiers non enregistrés | 1 |
| Registre de référence exclu | 1 |

Le registre est exclu de sa propre vérification.

Les 44 fichiers enregistrés et examinés présentent
des tailles et des empreintes conformes.

L'audit ne couvre pas les fichiers de l'archive
qui n'ont pas été extraits.

### 3.1. Réserve documentaire

Fichier non couvert par le registre :

artifacts/role_c_ready_20261216/document_verification.json

Ce fichier contient les déclarations suivantes :

- Rapport : 18 pages.
- Document d'acceptation : 7 pages.
- Vérification visuelle déclarée : oui.
- Tests Python déclarés : 87.
- Contrôles API déclarés : 17.
- Vérification navigateur déclarée : oui.

Ces chiffres proviennent de Role C et n'ont pas été
reproduits indépendamment dans l'environnement Role B.

Le fichier demeure exclu des preuves dont l'intégrité
est confirmée par le registre.

Aucune empreinte n'a été ajoutée rétroactivement au
registre original.

### 3.2. Décision technique provisoire

Statut : ACCEPTED_WITH_RESERVATION

Cette décision autorise la poursuite de l'audit et
des travaux d'intégration des ressources vérifiées.

Elle ne constitue ni une acceptation scientifique
finale ni un accord formel sur les contrats communs.

## 4. Module M5 — Géolocalisation

### 4.1. Ressources disponibles

- Contrat M5_ALERT_HANDOFF.md.
- JSON original de détection Fairview.
- Image originale de déclenchement.
- CSV des scores de détection.
- Enveloppe d'intégration proposée.
- Réponse M5 bearing-only.
- Code de l'adaptateur de détection.
- Code API de Role C.
- Tests de géolocalisation et de restriction.

### 4.2. Exemple Fairview

- Date : 05/09/2022.
- Caméra : bh-n-mobo-c.
- Résolution originale déclarée : 3072 x 2048.
- Première alerte : 22:49:09 UTC.
- Confiance M2 : 0,3895.
- Statut humain : PENDING_CONFIRMATION.
- Source : détection réelle fournie par Role A.
- Modèle : M2 v1.

Empreinte déclarée des poids M2 :

219ff762abbb764df85ccb33439055a0b7c1a58e6dea2af33ef267e669e99ec3

Les poids M2 ne sont pas encore disponibles localement
pour une vérification indépendante par Role B.

### 4.3. Restrictions obligatoires

L'intégration doit préserver les propriétés suivantes :

- location_policy : bearing_only.
- location : null.
- field_validated : false.
- approximate : true.
- ground_contact_verified : false.
- calibration_applicability_verified : false.
- detection_status : PENDING_CONFIRMATION.
- Géométrie d'incertitude : null.

La direction calculée demeure hypothétique sous
la calibration fournie.

Il est interdit de fabriquer une position terrain
ou de présenter une localisation non validée comme
une référence réelle.

Le critère de précision angulaire inférieur ou égal
à 2 degrés n'est pas établi.

### 4.4. Contrôles restant à effectuer

- Comparer le JSON original avec les réponses M5.
- Vérifier la conservation des champs sources.
- Vérifier les identifiants et les horodatages.
- Vérifier la géométrie et le repère des coordonnées.
- Vérifier les restrictions bearing-only.
- Vérifier le parcours de confirmation humaine.
- Intégrer les trois images de preuve après réception.
- Tester le contrat commun dans la plateforme Role B.

Statut M5 : INTEGRATION_PENDING.

## 5. Module M6 — Forecast

### 5.1. Ressources disponibles

- docs/contracts/forecast.schema.json
- docs/contracts/ROLE_B_FORECAST_HANDOFF.md
- artifacts/forecast_delivery/manifest.json
- artifacts/forecast_delivery/probability.tif

Ces quatre fichiers sont conformes aux références
du registre de la livraison.

### 5.2. Caractéristiques déclarées

- Version du contrat : 0.1.0-proposal.
- Portée : country_grid.
- Type : historical_replay.
- Date cible : 16/08/2025.
- Date source : 15/08/2025.
- Modèle : tunisia_convlstm_protocol_v2.
- Nombre de jours d'entrée : 3.
- Calibration déclarée : Platt.
- CRS : EPSG:4326.
- Format raster déclaré : COG.
- Type numérique : float32.
- Dimensions : 18 colonnes x 32 lignes.
- Résolution : 0,25 degré.
- NoData : -9999.
- Résolution métrique : null.
- Identifiant d'incendie : null.
- Facteurs explicatifs : liste vide.

Ces caractéristiques sont issues du manifest reçu.
La vérification physique du raster reste à effectuer.

### 5.3. Restrictions obligatoires

Le forecast représente une relecture historique.

Il ne constitue pas une prévision opérationnelle
en temps réel ni un périmètre d'incendie.

Les cellules NoData doivent être masquées et ne
doivent pas être assimilées à un risque nul.

La résolution de 0,25 degré ne doit pas être
présentée comme une résolution métrique de 375 m.

Aucune explication causale ne doit être inventée
lorsque top_drivers est vide.

L'extension country_grid doit faire l'objet d'un
accord contractuel entre les rôles concernés.

### 5.4. Contrôles restant à effectuer

- Validation JSON Schema du manifest.
- Vérification du SHA-256 interne du raster.
- Vérification physique du format COG.
- Vérification du CRS et du type numérique.
- Vérification des dimensions.
- Vérification des bornes géographiques.
- Vérification de la transformation affine.
- Vérification du masque NoData.
- Vérification des probabilités valides.
- Vérification de l'orientation de la grille.
- Intégration dans le dashboard.

Statut M6 : INTEGRATION_PENDING.

## 6. Intégration plateforme Role B

L'intégration devra séparer :

- Les détections M2 originales.
- Les futures décisions du filtre M4.
- Les résultats géographiques M5.
- Les produits probabilistes M6.
- Les décisions humaines de confirmation.

Les fichiers API reçus de Role C ne seront pas copiés
automatiquement par-dessus les modules existants.

Une inspection des interfaces et des conflits sera
effectuée avant toute fusion du code.

Les données reçues doivent rester identifiables
par leur provenance, leur version et leur statut.

## 7. Dépendances encore ouvertes

- Prédictions M2 TRAIN 2016-2021.
- Poids M2 v1 pour les tests d'inférence réels.
- Fenêtre complète des trois images Fairview.
- Validation indépendante des événements M1.
- Annotations humaines réelles nécessaires à M4.
- Accord collectif sur les contrats M5 et M6.
- Recette complète de la plateforme.

## 8. Conclusion

L'intégrité des 44 fichiers enregistrés et examinés
est confirmée.

Une réserve documentaire demeure pour un fichier
non couvert par le registre.

Les ressources disponibles permettent de poursuivre
les travaux d'intégration M5 et M6 sans attendre
l'entraînement M4.

La validation technique complète de la plateforme,
la validation scientifique indépendante et la recette
collective ne sont pas encore acquises.

Statut global : INTEGRATION_IN_PROGRESS.

## 9. Mise a jour de validation technique

Date : 18/12/2026

Cette section actualise les statuts provisoires des
sections precedentes sans supprimer leur historique.

### 9.1. Audit M5 Fairview

| Controle | Resultat |
|---|---:|
| Coherence semantique et geometrique | 32/32 |
| Recalcul temporel M2 | 11/11 |
| Provenance officielle des preuves | 35/35 |
| Total | 78/78 |

Les 80 scores de la sequence Fairview ont ete examines.

- Seuil M2 : 0.38.
- Regle glissante : 2 images sur 3.
- Declenchements glissants enregistres : 6.
- Declenchements glissants recalcules : 6.
- Divergences : 0.
- Premiere alerte : 2022-09-05T22:49:09Z.
- Delai apres ignition declaree : 360 secondes.

Aucune nouvelle inference M2 n'a ete effectuee.

Le statut humain PENDING_CONFIRMATION est preserve.

Le statut M5 bearing_only est preserve.

La localisation terrain et la geometrie
d'incertitude restent nulles.

### 9.2. Recuperation des preuves Fairview

Commit source :

3a3e2ea95e7d82368ac0e79227f5a4306fac548a

Les trois images originales ont ete extraites sans
reencodage depuis le commit Git.

Dimensions : 3072 x 2048.

Image 1 :

1662418028_+00239.jpg

SHA256 :

5b89b39bacd80d433f74f72b3d44d8a8c844fc74136d0d8c154f6d4e815872bd

Image 2 :

1662418088_+00299.jpg

SHA256 :

6b2c9326cdbaca8c07f2061605471cdbebc618e8a46759be0e452e6eedf2c05e

Image 3 :

1662418149_+00360.jpg

SHA256 :

185c6a8605933f79259e89b41b82d949779dd491232fc61d499efe9c737d5c09

Les trois empreintes correspondent integralement
au manifeste officiel evidence_receipt_20261217.json.

Empreinte du manifeste officiel :

ebccd914914a3818c75ecf3d8a7b044da5852631048b5c319697598eaf54f658

Le suffixe abrege c5d09 communique par email
etait une erreur de transcription.

Le suffixe reel est d5c09.

L'image 3 issue de Git est identique octet pour
octet a celle de l'archive Role C READY.

Aucune image n'a ete modifiee pour corriger
cet ecart documentaire.

### 9.3. Audit M6 Forecast

- Validation JSON Schema : PASS.
- Validation du manifest : PASS.
- Empreinte interne du raster : PASS.
- Audit physique du raster : 16/16.
- Comparaison JSON vers COG : 28/28.
- Total des deux suites comptabilisees : 44/44.

Caracteristiques verifiees :

- Format physique : GeoTIFF avec marqueur COG.
- Compression : DEFLATE.
- CRS : EPSG:4326.
- Dimensions : 18 x 32.
- Nombre de bandes : 1.
- Type : float32.
- Resolution : 0.25 degre.
- NoData : -9999.
- Cellules totales : 576.
- Cellules valides : 241.
- Cellules NoData : 335.
- Cellules atteignant le seuil : 4.
- Cellules differentes du JSON source : 0.
- Erreurs de coordonnees : 0.

Probabilite minimale valide :

0.00007486785762012005

Probabilite maximale valide :

0.12362220138311386

Probabilite moyenne valide :

0.008201719261705875

Seuil :

0.07185155153274536

Identifiant Forecast reproduit :

9bf52874-53d9-503b-a2b4-984e4deb4b8f

SHA256 du raster :

8e3528409221c01c523988abd4eca33064655f6c3f208aa6ecc3e9c0416233c3

SHA256 du JSON historique source :

9ce1ea3da81e0bc682a98b95a168efa1a086d1e4abe41a37402e040c0e9ba4d3

### 9.4. Provenance temporelle M6

Le fichier artifacts/protocol_v2/protocol.json
declare sequence_length = 3.

Le script scripts/export_forecast_delivery.py
renseigne input_days depuis cette configuration
avant la construction du manifest.

La coherence documentaire du champ input_days = 3
est donc etablie.

Le fichier selected_model.json declare ConvLSTM
comme modele retenu selon l'AP de validation 2023 H2.

Cette verification ne constitue pas une
reproduction de la selection scientifique.

Le modele ConvLSTM Tunisie a trois jours doit
etre distingue du benchmark WFTS a cinq jours.

Le cube source et les performances predictives
n'ont pas ete verifies independamment.

### 9.5. Environnement de validation

Python : 3.11.

Dependances utilisees :

- jsonschema : 4.26.0
- rasterio : 1.4.4
- numpy : 2.4.6

Les dependances d'integration devront etre
documentees dans les fichiers requirements
appropries apres inspection des branches.

### 9.6. Etat Git collectif

- Role B : 14327e8.
- Main : 55302c9.
- Detection M2 : 0dfded0.
- Role C integration : c273c74.
- Fairview evidence : 3a3e2ea.
- Collective acceptance : ef705a3.

La branche main contient deja les contributions
Role A, Role C integration et collective acceptance.

Elle ne contient pas integralement les dernieres
branches M2 Detection, Fairview Evidence et
notre commit Role B 14327e8.

Une branche de travail dediee sera utilisee pour
preparer l'integration sans modifier directement
main ou role-b.

### 9.7. Conclusion actualisee

Total des controles comptabilises :

122 controles reussis sur 122.

Les controles de schema JSON et les audits
d'integrite documentaire sont supplementaires.

La coherence technique des ressources examinees
est etablie dans le perimetre teste.

Restent ouvertes :

- La validation terrain M5.
- La verification independante du cube et des
  performances predictives M6.
- La certification exhaustive de la structure COG
  et du transport HTTP Range.
- L'approbation des contrats communs.
- L'integration dans la plateforme Role B.
- La recette collective A/B/C.

Statut : TECHNICAL_ASSET_AUDIT_COMPLETED_WITH_LIMITATIONS.



## 10. Integration collective et recette technique

Date : 18/12/2026.

### 10.1. Integration Git

Branche : integration/role-b-collective-20261218.

Base collective : 55302c9.

Commits d'integration :

- a9d9370 : integration du pipeline securise Role B M4.
- b36a05b : integration des contributions M2/M3 Role A.
- a548f9a : integration complete des preuves Fairview.
- 77cf574 : correction de formatage Markdown.
- a312726 : protection des ressources externes Tunisia.

L'audit d'ascendance confirme l'inclusion des huit
branches de reference.

Conflits non resolus : 0.
Branche originale role-b preservee : 14327e8.
Aucune donnee locale FIgLib ajoutee a Git.

### 10.2. Regression Role B

Tests executes apres fusion : 1264.
Tests reussis : 1264.
Echecs : 0.
Erreurs : 0.
Tests ignores : 0.

Les 162 images FIgLib TRAIN locales ont ete
copiees et verifiees par SHA256.

Les predictions utilisees dans les tests
d'integration M1/M4 restent synthetiques.

Ces tests ne constituent pas une validation
scientifique du classificateur M4.

### 10.3. Regression collective complete

Environnement : Windows, Python 3.11.9,
PyTorch CPU, FastAPI et Pytest.

Resultats :

- Tests recenses : 1445.
- Tests reussis : 1442.
- Tests echoues : 1.
- Tests ignores : 2.
- Sous-tests reussis : 763.
- Avertissements : 9.
- Duree : 984.67 secondes.
- Code de sortie Pytest : 1.

Taux de reussite sur les tests recenses : 99.79 %.

Journal :

regression_collective_finale_20261218_211941/results.txt

Unique echec observe :

tests/test_wfts_delivery.py::
WFTSDeliveryTests::
test_package_checksums_and_selected_threshold_provenance

Cause immediate : absence du fichier
artifacts/EmberWatch_Role_C_handoff.zip.

L'archive originale et le document M6 requis
n'ont pas ete retrouves dans les ressources
recues.

Le livrable authentique doit etre recupere.
Aucun test n'a ete supprime ou modifie pour
masquer cet echec.

Les deux tests ignores doivent etre identifies
precisement. Une limitation Windows relative
aux liens symboliques a ete observee lors
d'une regression collective precedente.

Les avertissements Tkinter, Rasterio et Affine
restent a documenter.

### 10.4. Ressources externes Role C

Trois ressources geographiques ont ete
extraites et verifiees par SHA256.

Douze ressources Role C supplementaires
ont ete extraites et verifiees.

Le ZIP WFTS analysis inputs a ete reconstruit
a partir de onze blobs Git originaux et d'un
checkpoint provenant de l'archive Role C.

Les douze empreintes attendues par les deux
notebooks correspondent exactement.

SHA256 de l'archive reconstruite :

b138afb8c616c84c701064f8811d0da4adb2bc9ef8be1a897d850831b2deccc2

Cette reconstruction ne constitue pas une
reproduction de l'analyse scientifique WFTS.

### 10.5. Recette visuelle Fairview

Serveur local : 127.0.0.1:8765.

Controles completes :

- Demarrage du service.
- Import du replay Fairview.
- Affichage de l'image et de la detection recue.
- Affichage des trois images originales.
- Affichage des scores CSV et du seuil.
- Verification de la condition temporelle 2/3.
- Confirmation humaine simulee.
- Conservation de la decision apres actualisation.
- Remise en attente de l'alerte.
- Conservation des deux decisions dans l'historique.

Scores de la fenetre de preuve :

- Image +239 s : 0.3010658621788025.
- Image +299 s : 0.4341479241847992.
- Image +360 s : 0.3894580900669098.

Seuil M2 : 0.38.

Alerte initiale reproduite : +360 secondes.

Statut final de la recette :
PENDING_CONFIRMATION.

Les decisions ont ete enregistrees dans une
base SQLite de recette isolee.

Aucune annotation scientifique M4 et aucune
nouvelle inference M2 ne sont revendiquees.

Les poids M2 n'etaient pas configures pour
cette session de replay.

### 10.6. Recette visuelle M5

Direction hypothetique affichee : 0.07 degre.

Statut : bearing_only.
Position terrain : null.
Precision terrain : non validee.

Les restrictions de calibration et de contact
au sol de la base de fumee sont affichees.

La pose historique de la camera n'est pas
certifiee pour la capture Fairview de 2022.

Le fonctionnement visuel est conforme
au perimetre restrictif M5.

La precision terrain et l'objectif de precision
angulaire ne sont pas scientifiquement valides.

### 10.7. Recette visuelle M6 Tunisie

Modele : tunisia_convlstm_protocol_v2.

Date source : 2025-08-15.
Date cible : 2025-08-16.

Type : historical_replay.
Resolution : 0.25 degre.

Controles reussis :

- Affichage des limites de la Tunisie.
- Affichage de la grille de probabilites.
- Filtrage des quatre cellules au-dessus du seuil.
- Affichage interactif des coordonnees.
- Affichage interactif des probabilites.
- Affichage de la nature historique du replay.

Cellule inspectee visuellement :

Latitude : 36.750.
Longitude : 10.000.
Probabilite affichee : 12.36 %.

Ce resultat correspond, apres arrondi, au
maximum de probabilite identifie dans le raster.

Le produit Tunisia reste distinct du cas
Fairview en Californie.

Aucune prevision en temps reel ni nouvelle
inference scientifique n'a ete effectuee.

### 10.8. Integrite apres recette

Serveur Uvicorn arrete proprement.
Worktree Git propre apres regression.
Aucune modification accidentelle suivie
par Git observee.

### 10.9. Limites et travaux restants

- Recuperer le ZIP WFTS Handoff authentique.
- Valider le dernier test collectif en echec.
- Identifier les deux tests ignores.
- Documenter les avertissements et dependances.
- Finaliser l'approbation des contrats communs.
- Recuperer les predictions M2 TRAIN et leur provenance.
- Finaliser la reconciliation M1.
- Executer le mining M4 sur les predictions reelles.
- Annoter et verifier les hard negatives.
- Construire et analyser le dataset M4.
- Entrainer et evaluer scientifiquement M4.
- Finaliser la revue collective A/B/C.
- Publier la branche d'integration et ouvrir une PR.

### 10.10. Conclusion

L'integration technique des contributions est
realisee localement dans une branche dediee.

La recette visuelle du dashboard est reussie
dans le perimetre historique teste.

La regression collective presente un echec
lie a une ressource externe manquante.

La certification scientifique complete et
l'acceptation collective definitive restent
ouvertes.

Statut :

COLLECTIVE_TECHNICAL_INTEGRATION_COMPLETED_WITH_LIMITATIONS


## 11. Actualisation de la recette collective - 22/12/2026

Responsable : Ghofrane Maaoui - Role B.

Cette section actualise les conclusions historiques
sans supprimer les preuves ni les observations precedentes.

### 11.1. Contexte

- PR #5 : Draft.
- Branche : integration/role-b-collective-20261218.
- Commit teste : b28ea8fb51d0e49e0fedb30eb3839ca48dd75b9c.
- Environnement : Windows, Python 3.11.9, Pytest 9.2.0.
- Reviewers : Achref Chaabane et Abd-Elmouhib-Souri.

### 11.2. Archive originale Role C

Archive : EmberWatch_Role_C_handoff.zip.

Taille : 2 294 872 octets.
Nombre d'entrees : 43.

SHA256 :

ec476ac8f24560d0090266f6c703d4489c4b9ed3dcd25c9f7d866c21218d0f79

Taille, SHA256 et CRC : PASS.

Archive originale transmise par Achref Chaabane.
Aucune reconstruction ni modification.
Ressource externe locale, non publiee dans Git.

### 11.3. Resolution de l'ancien echec

Test :

tests/test_wfts_delivery.py::WFTSDeliveryTests::test_package_checksums_and_selected_threshold_provenance

Cause historique : absence du ZIP handoff original.

Relance ciblee : 1 passed, 2 deselected.
Duree : 245.60 secondes.
Code de sortie : 0.

Journal : role_c_original_handoff_targeted_20261222.log

SHA256 :

a7b7a29b4fab5d07a749730e0563d7fa1d8bf7faf55c7f04d01851b0d0add39f

### 11.4. Regression collective actualisee

| Indicateur | 18/12/2026 | 22/12/2026 |
|---|---:|---:|
| Tests recenses | 1445 | 1445 |
| Tests reussis | 1442 | 1444 |
| Tests echoues | 1 | 0 |
| Tests ignores | 2 | 1 |
| Sous-tests reussis | 763 | 763 |
| Avertissements | 9 | 8 |
| Code de sortie | 1 | 0 |

Duree Pytest : 463.52 secondes.

Journal actuel : collective_regression_b28ea8f_20261222.log

SHA256 :

f603cccd9cc27a3d1514930507ec175c8b629db9c22532d878d32ee1b70f8a61

Journal historique conserve : results.txt.
Encodage historique : UTF-16.

SHA256 historique :

654115f71496aae5207364125038679e599acec86e9a37c34ebd5682dc1c3808

### 11.5. Skips et avertissements

Unique skip actuel : tests/test_evaluate_subsets.py:75.

Cause : creation de lien symbolique non autorisee
sous Windows (WinError 1314).

Le rapport historique confirme deux skips mais ne
contient pas leurs identifiants precis. Aucun rapport
JUnit complementaire n'a ete retrouve dans le
repertoire historique.

Les deux anciens skips ne sont donc pas identifies
avec certitude.

Les huit avertissements actuels concernent la
depreciation des operations affines dans Rasterio
et scripts/complete_role_c_evidence.py.

Les tests ignores ne sont pas comptes comme valides.

### 11.6. Comparaison avec Role C

Sur le meme head b28ea8f, Achref rapporte :
1435 passed, 10 skipped, 0 failed et 601 subtests passed.

Ses resultats concernent son propre environnement.
Ils ne remplacent pas la presente regression Role B.

### 11.7. Perimetre M4

Commit experimental publie sur role-b :

e3f8bd729e8859c24bad9f68928e5820ee2e6674

Ce commit n'est pas inclus dans le head b28ea8f.

Bilan VAL :

- 14 predictions reproduites sans difference numerique.
- 13 ROI dans l'evaluation principale.
- 10 ROI dans l'analyse haute confiance.
- 0 faux positif elimine.
- 1 vrai positif perdu.
- F1 M2 : 91.67 %.
- F1 M2+M4 : 86.96 %.
- Tests unitaires Shadow : 9/9.

Achref confirme les 9 tests unitaires, sans
reproduction independante des 14 predictions reelles
faute d'artefacts externes.

M4 reste experimental, sans gain demontre
et sans suppression des alertes M2.

Action operationnelle : PRESERVE_M2.

Integration proposee dans PR #5 par cherry-pick
cible apres synchronisation avec main.

### 11.8. Fairview et M6

PR #4 fermee sans merge selon Role C, ses preuves
etant deja reprises dans PR #5.

Restrictions maintenues :

- JSON source Fairview intact et PENDING_CONFIRMATION.
- Revue humaine separee.
- M5 bearing_only, location=null, sans polygone.
- Forecast Tunisie : historical_replay.
- Aucune attribution si top_drivers est vide.

Les controles physiques COG restent documentes
en section 9.3. La certification exhaustive COG
et HTTP Range reste distincte.

### 11.9. Actions restantes avant merge

- Correction, relecture et merge de PR #6.
- Synchronisation de la branche collective avec main.
- Documentation de la nouvelle grille M2 6x4 et
  preservation des identifiants Fairview historiques.
- Integration ciblee du commit M4 e3f8bd7.
- Nouvelle regression sur le futur head.
- Test M2 avec poids reels.
- Validation des contrats communs et de l'architecture.
- Validation et signature collective du PV.

Aucun nouvel entrainement M4 ni aucune nouvelle
annotation M5 ne sont demandes.

### 11.10. Conclusion actualisee

L'ancien echec lie a l'archive Role C est resolu.

La regression collective du head b28ea8f donne
1444 passed, 0 failed, 1 skipped et 763 subtests passed.

La validation scientifique et la recette finale
apres integration de PR #6 et de M4 restent ouvertes.

La PR #5 demeure en Draft.

Statut :

COLLECTIVE_REGRESSION_PASSED_FINAL_ACCEPTANCE_PENDING


## 12. Final collective synchronization and regression - 2026-12-23

### 12.1 Integration scope

The collective integration branch was synchronized with
`main` after the approval and merge of PR #6.

| Item | Commit |
|---|---|
| Approved PR #6 | `28663a05b6e649195c55139fb190728074bdd044` |
| Main after PR #6 merge | `bb92a80bf7be1709e31e663fdca6c5d25028d796` |
| Previous collective head | `379ba9573ad46236ae5e4ae29f2150a1fcf3dc46` |
| Collective main merge | `79aeaa7999ec19876c3eeb8bc332f3c9de5bc6fb` |
| Original M4 Shadow commit | `e3f8bd729e8859c24bad9f68928e5820ee2e6674` |
| Targeted Shadow cherry-pick | `7db2bb83baf214e158fe582a942153eda494e4ac` |
| Final tested technical head | `541f5b7ad1a8f37c4771a2bc2c3e094118d98d2e` |

The main merge matched the previously simulated tree:

`4c47ff6241980092d172a97ebfe953412b654c71`

No unresolved merge conflict remained.

The M4 Shadow cherry-pick was restricted to the five original
authorized files. All five committed blobs matched the source commit.

The subsequent Role B M1 commits `b60fbf2`, `f2cc499`
and `23a5714` were intentionally excluded from this collective scope.

### 12.2 M2 timestamp and grid compatibility

The approved PR #6 correction validates provided UTC timestamps
before mutation of temporal alert state.

The current 6 x 4 tile grid is distinguished from the historical
Fairview grid. The original archived tile identifiers 62 and 63
are preserved without retrospective reinterpretation.

The original Fairview alert remains PENDING_CONFIRMATION.

### 12.3 Collective artifact integrity

The following integrity controls passed before and after regression:

- Six original Fairview files preserved.
- Original Role C handoff ZIP preserved.
- Frozen M4 V2 model preserved.
- Original Shadow feature extractor preserved.
- Separate experimental M4 V3 delivery archive preserved.
- Previously generated regression evidence preserved.

Original Role C and M4 archives remain external delivery artifacts.

### 12.4 First collective regression and corrective action

The first complete regression on `7db2bb8` produced:

- 1474 passed.
- 1 failed.
- 2 skipped.
- 763 subtests passed.
- Pytest exit code: 1.

The failing test was:

`tests/test_annotation_store.py::TestAnnotationStore::test_save_annotation_revision`

The failure was caused by the strict revision chronology check
rejecting a timestamp that was not newer than the previous revision.

The synthetic test depended on successive calls to the system clock
without explicitly guaranteeing increasing revision timestamps.
The exact timestamps of the original failing execution were not
recorded.

A related parent-revision test presented the same timing dependency.

Both test methods were made deterministic by constructing explicit
UTC timestamps relative to session creation.

The correction was restricted to:

`tests/test_annotation_store.py`

Production chronology, provenance, parent-revision and rollback
protections were not weakened or modified.

Correction commit:

`541f5b7ad1a8f37c4771a2bc2c3e094118d98d2e`

The final correction validation produced:

- 10 successful repeated executions of the two corrected tests.
- 4 explicit security and revision checks passed.
- 386 targeted tests passed.
- 268 targeted subtests passed.
- Zero failures in the targeted regression.

The original failed regression remains preserved as historical
evidence and is not replaced by the corrected result.

### 12.5 Final collective technical regression

The complete pytest suite was executed on the exact technical commit:

`541f5b7ad1a8f37c4771a2bc2c3e094118d98d2e`

| Metric | Result |
|---|---:|
| Passed | 1475 |
| Failed | 0 |
| Skipped | 2 |
| Warnings | 8 |
| Subtests passed | 763 |
| Pytest exit code | 0 |
| Pytest execution time | 584.05 seconds |

Result: PASS WITH DOCUMENTED ENVIRONMENTAL LIMITATIONS.

This execution is distinct from the previous collective regression
on `b28ea8f` and the first post-integration regression on `7db2bb8`.

The targeted integration regression on `7db2bb8` also remains
available separately: 75 passed and 33 subtests passed.

### 12.6 Identified environmental limitations

The two skipped tests in the final complete regression were:

1. `tests/test_annotation_gui.py:1166`: local Tcl/Tk installation
   incomplete; missing `ttk/combobox.tcl`.
2. `tests/test_evaluate_subsets.py:75`: symbolic-link creation
   unavailable on the Windows host, WinError 1314.

The eight warnings were PendingDeprecationWarning messages
related to Rasterio affine transformation operations.

The skipped tests must not be reported as successfully executed.
No skip was introduced by the deterministic revision correction.

### 12.7 Scientific scope and operational safeguards

The integrated M4 Shadow implementation remains experimental
and isolated.

Operational policy: PRESERVE_M2.

The historical real-VAL pilot evaluated 13 eligible ROI:

- M2: TP=11, FP=2, FN=0.
- Experimental M2+M4 filtering: TP=10, FP=2, FN=1.

No operational false-alarm reduction was demonstrated by this pilot.
Automatic suppression of M2 alerts is not approved.

The separate M4 V3 scientific pilot is completed locally but is
not integrated into the collective branch. It does not demonstrate
scientific superiority or operational false-alarm reduction.

Fairview source bytes and original human-confirmation requirements
remain preserved. The M5 Fairview handoff remains restricted to
bearing-only interpretation, without an invented ground position.

Forecast evidence remains historical replay, not a live operational
forecast or field validation.

Technical regression is not a substitute for real-weight M2
acceptance, independent field validation, Docker build verification,
or collective acceptance signatures.

### 12.8 Regression evidence and SHA256 traceability

The following reports are preserved externally in the delivery
directory and are not committed to Git:

- `collective_integrity_7db2bb8_20261223.json`
  - SHA256: `c518d9beb554a0473619f856b996f0a81b939e95506ceefff293f877f8163330`
- `collective_targeted_7db2bb8_20261223.json`
  - SHA256: `43f91416f398dc6dbfcf4f5c83bca60e8f3bec6cf3cdc6dfb44aaf579c0ea2b4`
- `collective_global_regression_7db2bb8_20261223.log`
  - SHA256: `14083416c28c7a86f3c3e44b436da70b4b22b2a88878593f1bfe9c3259dc3a86`
- `collective_global_regression_7db2bb8_20261223.json`
  - SHA256: `7f86c60cce25ad52674aa79c42562f19a8eae93da2954b079f079c5b276c9ad4`
- `collective_annotation_regression_ic_08_3c_20261223.log`
  - SHA256: `fbb37620bbb1eca77f3a5c7baca497d2ef62d3ac4761fd7bd2051dc802f9e588`
- `collective_annotation_regression_ic_08_3c_20261223.json`
  - SHA256: `dc4f0552c912ed7d7c00ecee714079f0017b29eeb0312d7c9b90fa5ccdef5c21`
- `collective_global_regression_541f5b7_20261223.log`
  - SHA256: `1a71e229941a08dcf018c555c8be350a2b22d3695127cdc9c64c21af94e14839`
- `collective_global_regression_541f5b7_20261223.json`
  - SHA256: `f19089ec2785d44f4cad5b49e652e01637693465591c207991a957887d2bb418`


### 12.9 Closure status

- PR #6 merged into main: YES.
- Collective branch synchronized with main: YES.
- Authorized M4 Shadow integrated: YES.
- Deterministic annotation test correction committed: YES.
- Full regression on technical head 541f5b7: PASS.
- Separate M4 V3 model integrated: NO.
- Operational deployment approved: NO.
- Real-weight M2 collective acceptance: PENDING.
- Collective PV signature: PENDING.
- Final collective PR publication and approval: PENDING.

This update records the regression on the technical commit identified
above. The documentation update itself is subsequent to that
execution and requires its own final Git traceability.
