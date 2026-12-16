# Travail effectué avant les retours A/B / العمل المنجز في انتظار الفريق

## Livré le 16 décembre 2026

1. État de l’art ciblé bilingue, 10 sources primaires et positionnement des modèles.
2. Comparaison explicite du protocole WFTS avec la publication et proposition de décision non approuvée.
3. Deux tuiles Copernicus GLO-30, extrait caméra natif, datums, hashes et 72 tests de couverture.
4. Quatre sondages de sensibilité de rayons sur deux DEM, sans les présenter comme vérité terrain.
5. Agrégation des erreurs figées de 24 scènes/21 événements, CSV et traitement explicite des F1 indéfinis.
6. Correction documentaire du terrain Tunisie vers Skadi blended HGT ; aucun ancien cube/poids réécrit.
7. Quatre tests nouveaux du sampler DEM ; suite complète : 75 tests, aucun échec ni skip.
8. Rapport Word et registre 24 critères mis à jour ; C20/C21 établis dans leur portée, autres réserves conservées.

من جهتنا جهّزنا الأدلة والوثائق التي لا تتطلب ردّ الزملاء. لا نغيّر أوزان الموديل، معايرته أو مصدر DEM في التطبيق بسبب إضافة وثيقة. لا نعدّ إعادة صياغة شرطٍ دليلًا على تحقّقه.

## Ne peut pas être clôturé par une simple relance

- **C03 :** même protocole que l’article : différences documentées ; décision de l’encadrant absente.
- **C07 :** tailles d’incendies indépendantes : pas de correspondance vérifiée avec les événements WFTS. Le proxy de pixels reste nommé proxy.
- **C12/C14 :** précision M5 : zéro référence angulaire/terrain acceptée. L’annotation indépendante, la pose et les incertitudes sont nécessaires.
- **C13/C15 :** hauteur/pose, surface pertinente et incertitude : l’acquisition Copernicus ne remplace pas leur vérification.
- **C10/C16/C22/C23 :** accord contrats, sortie réelle compatible, intégration et recette collective D6/D7 : retours Ghofrane/Mouhib puis essai commun.
- **C24 :** portée Stage 2 : adaptation à confirmer avec l’encadrant ; aucun score Mesogeos ni triangulation inventés.

Les propositions sont prêtes à examiner ; elles ne constituent pas une acceptation signée. Il n’est pas nécessaire de relancer le benchmark WFTS configuré, qui est terminé. Une reproduction stricte ou une extension multi-fold serait un nouveau travail à convenir.

## Prochain parcours à réception des retours

Recevoir et vérifier les repères/capture compatibles ; figer le schéma ; archiver image et transformations ; tester détection → M5 → API/dashboard ; vérifier COG/date/NoData ; conserver requêtes/réponses et captures ; seulement ensuite actualiser les critères concernés.

Le guide et la vidéo du 15 décembre restent utilisables pour la démonstration locale et annoncent leur périmètre historique de tests. Le nouveau rapport précise le contrôle logiciel du 16 décembre. Aucun message n’a été envoyé aux collègues par cette opération.
