# Retour d’annotation M5 / مراجعة عودة نقاط المعالم

16 décembre 2026. Le paquet de Mouhib est reçu et contrôlé : dix fichiers,
CRC valide, deux points proposés, une fiche de trois repères, cinq captures
PeakFinder, deux vues annotées et une note de comparaison. Les originaux sont
préservés, sans second CSV ni modification des statuts.

## Apport concret / شنوّة زاد الملف

| Repère | Pixel original déclaré | Incertitude déclarée dans la fiche | Statut effectif |
|---|---|---|---|
| San Jacinto Peak, GNIS 248862 | (2206,977) | ±10 px | Corroboration IA, pending_independent_review |
| Gordon Point, GNIS 271368 | (1500,1003) | ±20 px | Corroboration IA, pending_independent_review |
| Morgan Hill, GNIS 1661061 | Aucun pixel | Non applicable | Présence rapportée, pas de point utilisable |

L’écart entre la proposition San Jacinto (2202,974) et le retour (2206,977)
est exactement 5 px. Il exprime l’accord entre deux propositions, pas une
erreur de référence ni la réussite du critère ≤2°. Les identités notées
« confirmées » dans la fiche sont des conclusions rapportées de cette méthode,
pas des identités certifiées indépendamment par notre contrôle.

الملف يساعد في تأييد هوية القمم، لكنه يصرّح بوضوح أن التأشير بمساعدة Claude.
لا نبدّل هذا الوصف إلى مراجعة بشرية مستقلة. ترك Morgan Hill بلا بكسل قرار
سليم عندما لا يكون الشكل واضحًا؛ لا نعوّضه بتخمين.

## Contrôles effectués

- Hashes des dix fichiers et de l’archive ; CSV conservé octet pour octet.
- Pixels dans le repère original 3072×2048, identifiant caméra et timestamp cohérents avec la capture HPWREN du 05/10/2026 à 20:30:04 UTC déjà conservée.
- JPEG annotés : crops/agrandissements de revue (1600×720 et 2000×520), pas nouveaux repères de coordonnées. Ne pas reprendre leurs pixels comme coordonnées originales.
- La fiche déclare absence d’utilisation des projections M5 et ouverture du dossier 02 après gel. Nous enregistrons cette déclaration ; les fichiers ne permettent pas d’attester indépendamment la chronologie.
- Le vrai CLI `evaluate_hpwren_bearings.py` rejette le CSV inchangé comme non `reviewed_independent`, avant écriture de toute métrique. Le journal est conservé.
- Aucun résidu angulaire de ces nouveaux points, ajustement de pose ou score de précision n’a été calculé.

## Réserves à résoudre / نقاط المراجعة المتبقية

**Valeurs réparties entre deux CSV.** Le CSV initial garde pixel_uncertainty_px
vide, alors que la fiche contient 10 et 20. used_for_pose_fitting vaut `unknown`
dans le CSV et `non` dans la fiche. Nous ne remplaçons pas les déclarations
originales ; une future revue devra les rendre cohérentes avec ce qui a
effectivement été vérifié. Les incertitudes de coordonnées/azimut et la preuve
de calibration restent absentes ; bearing_frame reste `unknown`.

**Point de vue PeakFinder.** L’URL visible et la fiche utilisent
(33.335, −116.919), 1651 m ; le profil conservé indique
(33.33462, −116.91938). L’écart horizontal approximatif des deux entrées vaut
55,06 m. C’est une différence d’entrées, pas une erreur mesurée de caméra.
L’altitude 1651 m n’établit pas la hauteur de l’optique ou son datum. Pour les
repères proches, revoir un panorama depuis le point caméra documenté et avec
une hauteur justifiée, sans adapter yaw/pitch aux points de test.

**Nature de la référence.** Une silhouette calculée est un outil d’identification,
pas un levé de terrain. Les coordonnées GNIS restent NAD83 ; le datum caméra et
les incertitudes ne sont pas certifiés. Un sommet de végétation n’est pas
automatiquement le point terrain exact du DEM. San Jacinto dépasse le domaine
de 10 km du solveur local ; ne pas en faire une référence de position M5.

**Deux dates différentes.** Cette annotation concerne la photo d’octobre 2026.
Elle ne résout pas la validité de cette pose pour la détection Fairview de
septembre 2022. Cette dernière reste en mode bearing-only, sans position de feu.

الخمس لقطات ليست خمس مراجع مستقلة؛ هي طرق عرض لنفس المحاكاة. لا نعتبرها
قياسات GPS أو حقائق أرضية. الفرق بين مرجع 2026 وصورة 2022 يبقى قائمًا، حتى
إذا صار اتفاق على هوية القمم في صورة 2026.

## État d’acceptation

C12 reste non validé : **zéro référence angulaire indépendante acceptée**.
C14 reste non validé : **zéro référence terrain indépendante acceptée**.
C16 a une vraie détection reçue et un transport bearing-only testé, mais pas
une chaîne de géolocalisation terrain validée ni une recette dashboard commune.

La suite est une revue réellement indépendante des identités/pixels, du point
caméra, des datums, des incertitudes et de l’applicabilité de pose. Si elle est
faite, son statut doit la décrire fidèlement, avec séparation des points de
réglage et de test. Ne pas changer les cellules simplement pour faire passer
le programme. La fiche IA initiale reste une pièce de corroboration traçable.

Reproduction locale : `.venv/Scripts/python.exe scripts/review_m5_annotation_receipt.py`.
Preuves : `artifacts/m5_annotation_receipt_20261216/review.json`,
`receipt_manifest.json` et `formal_gate_check.log`. Aucun poids, calibration,
CSV de référence accepté ou score scientifique antérieur n’est modifié.
