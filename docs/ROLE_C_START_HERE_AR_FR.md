# Role C — version prête avec les preuves disponibles

État du 16 décembre 2026 après réception de la détection et des annotations de Mouhib.
Ce fichier est l’entrée actuelle. Les rapports/vidéos datés précédents restent
des instantanés ; leurs chiffres de tests et listes « fichiers attendus » ne
doivent pas effacer les réceptions plus récentes.

## Démarrer et vérifier / التشغيل والتثبّت

Depuis la racine EmberWatch, avec l’environnement Python du projet déjà installé :

```powershell
.venv\Scripts\python.exe scripts\verify_role_c_ready.py
scripts\start_role_c_demo.ps1 -Port 8003
```

Ouvrir [la carte](http://127.0.0.1:8003/) puis [le test M5](http://127.0.0.1:8003/m5-alert).
Cliquer **Charger l’exemple réel Fairview (2022)** puis **Analyser**. Le JSON Role A
v1 passe directement, sans renommage manuel. La réponse conserve le record
original et `PENDING_CONFIRMATION`, avec une direction hypothétique, `location=null`
et aucun polygone. C’est le comportement attendu avec la crête et la pose non
vérifiée pour 2022.

المثال الحقيقي يخدم في الواجهة. غياب موقع الأرض ليس panne : الداتا الموجودة
لا تثبت قدم الحريق ولا صلاحية معايرة 2026 لصورة 2022. ما نجموش نختلقوا نقطة
باش نكمّلوا مسارًا شكليًا. المثال الاصطناعي يبقى منفصلًا لاختبار تقاطع التضاريس.

Le port 8003 évite les anciennes versions laissées sur 8000–8002. Un serveur
déjà démarré sans reload ne charge pas les nouveaux modules : arrêter uniquement
son propre terminal avec Ctrl+C puis relancer. Le script reste limité à loopback.
Pas besoin du ZIP WFTS de 48 Go ni de GPU pour consulter cette démo.

## Fichiers actuels / الملفات المعتمدة

- Rapport consolidé et tableau : `EmberWatch_Role_C_Delivery_20261216_AR_FR.docx` et `EmberWatch_Role_C_Acceptance_Delivery_20261216_AR_FR.docx` dans docs/.
- Revue de détection : `M5_MOUHIB_FAIRVIEW_REVIEW_AR_FR.md` ; source et réponse sous `artifacts/m5_mouhib_fairview_20261216`.
- Revue d’annotation : `M5_ANNOTATION_RECEIPT_AR_FR.md` ; les deux propositions sont **pending**, sans référence promue.
- Protocole WFTS : `WFTS_PROTOCOL_DEVIATIONS_AR_FR.md` ; littérature : `ROLE_C_ETAT_ART_AR_FR.md`.
- DEM : `ROLE_C_DEM_DECISION_AR_FR.md` ; erreurs : `WFTS_ERROR_REVIEW_AR_FR.md`.
- Guide détaillé : `ROLE_C_RUNBOOK_AR_FR.md`. La vidéo du 15/12 reste une démo historique commentée ; elle ne montre pas le nouveau chargement Fairview.
- Dernier procès-verbal logiciel : `artifacts/role_c_ready_20261216/tests.log` et `api_verification.json`.

## Ce que Ghofrane reçoit

`POST /api/v1/m5/geolocate` accepte les champs canoniques M5 ou le record Role A
v1 avec ses extensions de dimensions et base. Le chemin v1 est volontairement
bearing-only dans cette version ; des champs supplémentaires demandant une
position ne changent pas cette restriction. `status` désigne le résultat M5,
`detection_status` la confirmation humaine. `source_detection` conserve le v1.
Les routes GET de l’exemple sont fixes ; aucun chemin arbitraire n’est exposé.

Le contrat et le COG forecast restent proposés à Role B. L’API locale accepte
le preflight POST pour développement ; le domaine CORS final, le stockage et
la version commune sont à fixer côté plateforme. La recette locale n’est pas
la preuve d’un déploiement ou de la chaîne dashboard finale de Ghofrane.

## Fermeture réaliste / شنوّة ينجم يتقال توّة

Benchmark configuré, calibration, explications échantillonnées, cas tunisien,
Copernicus, code de géométrie, transport réel limité, tests et documentation sont
livrés. Aucun réentraînement WFTS n’est nécessaire pour ces livrables.

Restent comme limites d’acceptation : exactitude M5 et pose/hauteur, indépendance
des références, vraie taille des incendies, accord des écarts de protocole et
intégration finale A/B. Aucune annotation supplémentaire n’est demandée à Mouhib
par défaut ; une éventuelle validation indépendante doit être organisée avec
l’équipe/l’encadrant. Il ne suffit pas de changer les statuts du CSV.

بالداتا الموجودة، العمل جاهز للعرض والتسليم ضمن هذه الحدود. هذا لا يعني أن
كل شرط علمي أو ميداني صار مثبتًا. ما نعاودوش نطلبوا نفس الملفات من موهيب،
وما نعتبرش انتظار موافقة أو مرجع مستقل bug برمجي.
