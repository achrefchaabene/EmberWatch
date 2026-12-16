# DEM — Copernicus acquis, datum et usage M5

16 décembre 2026. Deux tuiles Copernicus GLO-30 publiques couvrant N33/W117 et N33/W118 ont été téléchargées et vérifiées. Un extrait local 1009×973 en EPSG:4326, float32 et sans NoData a été créé sur la grille source. Les hashes, URLs, transform et tests sont dans `artifacts/role_c_closure_20261216/copernicus_evidence.json`.

توّة مصدر Copernicus المطلوب موجود فعلًا لمنطقة الكاميرا، مع ملف مقصوص وبصمات. هذا يغلق نقص الاقتناء في T11، ولا يثبت دقّة كاميرا أو موقع حريق، ولا يغيّر تلقائيًا التضاريس المستعملة في التطبيق.

## Systèmes de hauteur / مراجع الارتفاع

Copernicus est un **modèle de surface** incluant végétation/bâtiments. Son datum vertical est EGM2008 ; Skadi utilise EGM96. Les élévations ne se comparent pas comme des erreurs sans transformation verticale adaptée. Sources : [Copernicus, fiche produit](https://dataspace.copernicus.eu/explore-data/data-collections/copernicus-contributing-missions/collections-description/COP-DEM), [Handbook 6.1, §1.2.1](https://dataspace.copernicus.eu/sites/default/files/media/files/2026-10/geo1988-copernicusdem-spe-002_producthandbook_i6.1.pdf), [format Skadi](https://github.com/tilezen/joerd/blob/master/docs/formats.md).

الارتفاع فوق EGM2008 ليس نفس المرجع العددي لـEGM96. كما أن سطح الأشجار أو البنايات ليس دائمًا الأرض العارية المطلوبة لقاعدة الدخان. لا نعتبر الفرق بين المنتجين خطأ قياس، خصوصًا مع اشتراك بعض المصادر الأصلية.

## Vérifications réalisées

- Deux GeoTIFF sources, chacun 3600×3600, une bande et CRS cohérent ; environ 77 Mo au total.
- Extrait natif : 981 757 pixels valides, zéro NoData ; pas de décalage artificiel de grille.
- 72 points autour de la caméra à 10 km sont dans le support d’échantillonnage.
- Quatre pixels de sondage géométrique, explicitement synthétiques, ont été calculés avec chaque DEM. La caméra est placée à **surface de chaque DEM + 35 m supposés** : ce ne sont pas deux mesures de la même hauteur absolue levée.
- Le sampler séparé est testé sur interpolation, centres pixels, NoData et rejet du mauvais CRS.

Les séparations horizontales de ces sondages décrivent une sensibilité au choix de surface et d’hypothèses ; elles ne sont ni erreurs de localisation, ni une enveloppe garantie. L’azimut optique est identique car le DEM ne change pas la lentille ou la pose.

## Décision technique / القرار التقني

Le service existant conserve Skadi/EGM96. Le Copernicus est un livrable d’acquisition et de revue, pas un remplacement silencieux. Avant intégration : décider la surface pertinente et le datum, vérifier hauteur de montage/pose, documenter la transformation verticale si une hauteur externe est utilisée, puis répéter le test avec références indépendantes. Ne jamais passer une hauteur EGM96 à un terrain EGM2008 comme si les datums étaient identiques.

التطبيق يبقى على Skadi إلى أن تُراجع الارتفاعات والمعايرة. المطلوب من موهيب وغفران ليس إعادة تدريب، بل مثال كشف متوافق وربط واضح دون تغيير معنى الحقول.

## Correction de provenance Tunisie

Le builder historique nommé SRTM télécharge en réalité `elevation-tiles-prod/skadi`. Le nom de dossier et les anciens attributs ne prouvent pas un produit SRTM pur. La documentation et les futurs attributs du builder sont corrigés vers **Mapzen/Tilezen Skadi blended HGT, EGM96** ; les anciens cubes/poids et leurs hashes ne sont pas réécrits. La pente reste un gradient de grille 0,25°, pas une pente à 30 m. Cette correction de provenance ne crée pas de nouvelles métriques.

Attribution de l’extrait : produced using Copernicus WorldDEM-30 © DLR e.V. 2010-2014 and © Airbus Defence and Space GmbH 2014-2018 provided under COPERNICUS by the European Union and ESA; all rights reserved.

Reproduction : `.venv/Scripts/python.exe scripts/complete_role_c_evidence.py` ; sources [AWS registry](https://registry.opendata.aws/copernicus-dem/) et [documentation COG](https://copernicus-dem-30m.s3.amazonaws.com/readme.html). Le script réutilise les sources locales déjà acquises.
