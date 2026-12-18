# Recette collective EmberWatch / اختبار قبول الفريق

17 décembre 2026. Base : `main` au commit `6e12b05`, puis ajouts de recette sur
`codex/collective-acceptance-20261217`. Ce travail ne remplace pas une validation
terrain ni l'accord de toute l'équipe. Les cases du PV restent à signer.

## Démarrer

Depuis le checkout préparé, avec les dépendances API et les assets READY :

```powershell
scripts\start_collective_acceptance.ps1 -Port 8004 -PythonExecutable '..\EmberWatch\.venv\Scripts\python.exe'
```

Sur une autre machine, adapter le chemin au Python de l'environnement installé.
Ouvrir http://127.0.0.1:8004/. Le service reste sur loopback : pas d'accès réseau
public, pas d'authentification. SQLite suffit à la recette locale ; ce n'est pas
la livraison PostGIS/authentification de production de Role B. Aucun token ni
compte fictif n'est créé. Les noms de relecteurs sont déclaratifs, pas vérifiés.

## Parcours commun, 15–20 minutes

1. Achref charge **Charger le replay Fairview**. Vérifier caméra, image originale,
   boîte, confiance et date UTC `2022-09-05T22:49:09Z`. Le libellé REPLAY REÇU
   doit rester visible : cette action n'exécute pas une nouvelle détection M2.
2. Ghofrane saisit son nom et un motif, confirme ou écarte l'alerte. Vérifier
   l'historique (ancien/nouveau statut, motif, UTC), puis recharger la page.
   Le JSON source est conservé ; `review_status` porte la décision actuelle.
3. Remettre en attente avec justification, puis rejouer un autre choix si utile.
   Un second navigateur resté sur une ancienne révision doit recevoir un conflit
   et recharger, jamais écraser silencieusement une décision concurrente.
4. Achref calcule la direction indicative : `bearing_only`, aucun point terrain,
   précision non validée. La confirmation de fumée ne valide pas le lieu du feu.
   M5 est accepté avec réserve pour la démo selon l'accord rapporté par Achref.
5. Ouvrir **Carte Tunisie**. Source `2025-08-15`, cible `2025-08-16`, replay
   historique séparé de Fairview 2022. Tester carte, filtre, GeoJSON et raster.
6. Arrêter puis relancer le serveur avec le même chemin SQLite. Vérifier le
   statut et l'historique conservés. Ne pas effacer la base pour simuler ce test.
7. Mouhib apporte les poids M2 dont le SHA-256 est dans `artifacts/m2_metrics.json`.
   Configurer `EMBERWATCH_DETECTOR_WEIGHTS` puis redémarrer. Envoyer des images
   d'une caméra dans l'ordre temporel, avec les timestamps réels. Règle inchangée :
   2/3 à 0,38. Une nouvelle alerte doit apparaître dans le registre persistant.
   L'image de revue est un PNG du frame décodé sans crop ; le hash de l'upload
   original est conservé. La base fournie est une heuristique non validée.

Les poids ne sont pas installés dans ce checkout : l'inférence réelle est donc
**à faire**, pas déclarée réussie. Un test avec faux détecteur vérifie seulement
le transport et l'archivage. Mise à jour du 17/12 : les deux images précédant
l'alerte ont été reçues ; les trois `evidence_frames` sont disponibles dans la
galerie du dashboard. Leurs dates sont 22:47:08, 22:48:08 et 22:49:09 UTC.
Les scores reçus sont 0,3011 / 0,4341 / 0,3895 : la fenêtre 2/3 déclenche à la
troisième image. Sur les 80 lignes du CSV reçu, le champ `alert` correspond au
déclencheur glissant 2/3, pas à chaque nouvel épisode de la règle avec hysteresis.
Cette vérification ne relance pas M2 et ne mesure pas F1 ou délai moyen.
La fenêtre de trois preuves est complète ; toutes les images de la séquence
source ne sont pas pour autant présentes.

## PV et limites

Compléter `RECETTE_COLLECTIVE_PV.csv` : résultat observé, preuve, nom et date.
Les tests automatiques et les essais de l'assistant ne signent pas la recette
au nom de l'équipe. Le scénario local a été ramené à PENDING_CONFIRMATION après
le test technique ; ses deux décisions d'essai restent visibles et identifiées.

Les bases/images locales sont ignorées par Git. Conserver une copie de la base
après arrêt du service pour archiver la recette. Le volume Compose `review-state`
est distinct du fichier utilisé par le démarrage PowerShell. Docker n'a pas été
exécuté ici. Les anciens `/api/v1/alerts` gardent leur historique mémoire M2 ;
le dashboard utilise `/api/v1/review/alerts`, registre persistant de recette.

## بالتونسي

نجرّبوا مع بعضنا: نحمّلوا مثال Fairview القديم، نثبتوا الصورة والتاريخ والـbox،
نسجّلوا قرار باسم الشخص وتعليل، وبعد نعاودوا نفتحوا الصفحة والسيرفر باش نثبتوا
الحفظ. اتجاه M5 يبقى تقريبي بلا نقطة أرضية مؤكدة. خريطة تونس حالة أخرى بتاريخها.
الـreplay ما يعوّضش تشغيل الكشف بأوزان موهيب. هالاختبار الأخير يلزم أوزان M2
وصور متتابعة، ونكتبوا نتيجته في الـPV بعد ما يتعمل فعليًا. ما نمضيوش باسم الفريق.
