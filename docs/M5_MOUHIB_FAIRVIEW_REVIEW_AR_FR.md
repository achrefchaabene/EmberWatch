# Exemple M2 reçu — revue M5 / مراجعة مثال موهيب

16 décembre 2026. Archive `m5_example.zip` reçue de Mouhib, CRC valide, cinq
fichiers. SHA-256 archive : `575be88daad2730aba45ad2a056c4bab06f5f20be70bb786258afa583f468cc3`.
Originaux conservés dans `artifacts/m5_mouhib_fairview_20261216` ; aucun pixel
de l'image originale ni score M2 n'a été modifié. Le détecteur n'a pas été relancé.

## Ce qui est vérifié

- Image 3072×2048, caméra `bh-n-mobo-c`, Fairview 2022.
- 80 lignes de scores, 39 avant ignition et zéro alerte avant ignition dans ce fichier.
- Règle temporelle recalculée : au moins 2 des 3 dernières lignes avec score ≥0,38 ; zéro désaccord avec la colonne alert. Pas d'audit supplémentaire de cohérence spatiale.
- Premier déclenchement `1662418149_+00360.jpg`, 2022-09-05T22:49:09Z, +360 s ; box et confiance cohérentes avec les arrondis du JSON.
- `tiles=[62,63]` est cohérent avec une grille fixe 224 px pour référencer la box, même sans inférence par tuilage. Aucune transformation inverse n'est nécessaire.
- Le snapshot GitHub `m2-detection/artifacts/m2_metrics.json` annonce le même hash complet `219ff762abbb764df85ccb33439055a0b7c1a58e6dea2af33ef267e669e99ec3`. Le bloc D-Fire dHash-disjoint contient 3262 images, mAP50 0,8397, precision 0,8295, recall 0,7959. C'est un résultat déclaré et versionné de M2, pas un recalcul local des poids.

تثبّتّ من التوافق الداخلي للملفات وقاعدة الإنذار، لا من إعادة تشغيل YOLO. المثال يأتي من validation، وليس test جديدًا. ست دقائق في تسلسل واحد لا تقيس متوسط وقت الكشف M3 ولا تثبت F1 عامّة أو عدد إنذارات لكل camera-day. dHash لا يثبت فصل كاميرا أو حدث مستقل.

Sources branche : [métriques M2](https://github.com/achrefchaabene/EmberWatch/blob/m2-detection/artifacts/m2_metrics.json), [contrat détection](https://github.com/achrefchaabene/EmberWatch/blob/m2-detection/src/detection/contract.py). Les blobs GitHub et snapshots reçus sont enregistrés dans le manifeste de réception.

## Compatibilité et mapping

| Champ Role A | Champ M5 |
|---|---|
| t_first_detection | timestamp |
| image_width / image_height | image_size = [3072,2048] |
| smoke_base_px | smoke_base_pixel |
| box, camera_id, alert_id | mêmes valeurs |
| status | detection_status, séparé du statut géométrique |

Le JSON original est conservé. L'enveloppe proposée pour Role B porte séparément
`source_alert` et `m5`. Les extensions ne doivent pas être perdues par un modèle
Pydantic v1 qui ignore les champs supplémentaires. La version du contrat M5
reste une proposition, sans accord automatique de Ghofrane.

## Pourquoi aucune position terrain n'est fournie

Le zoom montre la fumée visible au-dessus de la crête. Le point proposé est une
heuristique dérivée du bord de box ; le contact réel avec le terrain n'est pas
confirmé. Le modèle optique est daté du 05/10/2026, la frame du 05/09/2022.
Caméra de même nom et dimensions identiques ne prouvent pas une pose stable.

نستعمل المثال لتجربة مرور البيانات وحساب اتجاه افتراضي فقط. لا نقدّم تقاطعًا
مع crête كموقع الحريق، ولا نقول إن azimut صحيح قبل إثبات صلاحية المعايرة.

Le service est testé en mode `bearing_only`, avec interdiction explicite de
calculer le terrain. La réponse contient azimut hypothétique 0,071032° et
élévation hypothétique +0,433789° sous calibration 2026 ; `location=null`,
`uncertainty.geometry=null`, `field_validated=false`, confirmation humaine
toujours `PENDING_CONFIRMATION`. Ces angles ne sont pas des erreurs mesurées
ni des directions géographiques indépendamment validées.

## Ce qui manque pour la suite

1. Revue indépendante des repères et applicability historique de pose, annoncées séparément par Mouhib.
2. Deux images d'evidence nommées dans le JSON (1662418028 et 1662418088) ne sont pas incluses dans cette archive ; elles restent utiles pour le replay complet, sans empêcher ce test de transport.
3. Un contact sol réellement vérifié pour toute future estimation de position ; s'il est occulté, conserver bearing-only au lieu de forcer un point.
4. Accord Ghofrane sur mapping/extensions, conservation de la confirmation humaine et affichage « direction hypothétique » ; recette dashboard non exécutée ici.

C16 est donc **partiellement avancé** : une vraie sortie est reçue et l'API locale est testée, mais la chaîne terrain/plateforme et l'acceptation M5 ne sont pas closes. C12 et C14 restent non validés. Aucun résultat WFTS ou calibration M2 n'a changé.
