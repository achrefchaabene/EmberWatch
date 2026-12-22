# Cas tunisien rétrospectif de juillet 2023

## Résultat établi le 14 décembre 2026

Le ConvLSTM Tunisie sauvegardé a été exécuté avec trois jours de contexte se
terminant le 26 juillet pour produire une carte du 27 juillet 2023. Les sorties
sont isolées dans `artifacts/tunisia_case_2023` ; le replay courant du dashboard
n'a pas été remplacé. Aucun entraînement ni ajustement de seuil n'a été fait.

La boîte de contexte du nord-ouest couvre 8,25–9,5° E et 36,25–37,25° N. Elle
n'est ni un périmètre d'incendie ni une localisation d'ignition confirmée.
Les données FIRMS filtrées contiennent 23 détections le 24 juillet, 72 le 25,
2 le 26 et aucune le 27 dans cette boîte. Pour le 27, les 19 cellules terrestres
éligibles de ce contexte ont zéro label positif et zéro alerte au seuil gelé.
Ces comptes sont descriptifs ; un jour sans positif ne permet pas de mesurer
l'AP d'un incendie ni de conclure à une détection parfaite.

![Contexte du replay](../artifacts/tunisia_case_2023/replay_context.png)

## Source satellite indépendante

Le [produit UNOSAT 3647](https://unosat.org/products/3647) porte sur Tabarka et
El Krib. Sa [carte originale](https://unosat.org/static/unosat_filesystem/3647/UNOSAT_A3_Natural_Portrait_FR20230725TUN_GouvernoratJendouba_27072023.pdf)
utilise une observation Sentinel-2 du 27 juillet 2023 à 10:20 UTC, publiée le
28 juillet. Elle rapporte environ 29 km² potentiellement brûlés sur une zone
analysée d'environ 2 800 km². Les encarts comparatifs sont des images Pléiades
du 24 juin et du 26 juillet, pas une paire Sentinel-2 avant/après. UNOSAT décrit
son analyse comme préliminaire et non validée sur le terrain.

Le PDF source est conservé avec son SHA256 dans `case_evidence.json`. Les nombres
de la carte concernent toute sa zone d'analyse, pas nécessairement notre boîte
ou un seul incendie de Melloula. Le modèle n'a pas été évalué pixel à pixel
contre le périmètre UNOSAT.

## Interprétation et domain gap

Une surface brûlée cumulée reste visible après extinction ; un produit journalier
de feu actif peut alors ne rien détecter. La différence entre UNOSAT et les labels
du 27 juillet n'est donc ni une contradiction ni une preuve d'erreur/succès du
modèle. Le maillage 0,25° ne restitue pas un périmètre Sentinel-2 de 10 m.
Les nuages, passages orbitaux, combustibles et reliefs créent d'autres écarts.

Cette date appartient à 2023 H2, période de sélection du modèle/seuil Tunisie.
La calibration de 2023 H1 et le seuil rétrospectif ne reconstituent pas un système
qui aurait été disponible en juillet 2023. Il s'agit d'un cas qualitatif dans une
période déjà utilisée, pas d'un test aveugle ou d'une validation opérationnelle.
La réserve de provenance FIRMS sur le champ Type reste celle de l'audit existant.

## Paire Sentinel-2 acquise le 15 décembre 2026

Deux scènes L2A de la même tuile 32SMF ont été acquises sous forme de fenêtres
COG natives, non de produits SAFE complets : `S2A_32SMF_20230712_0_L2A`
et `S2B_32SMF_20230727_0_L2A`. Les limites sont 8,60–8,85° E et
36,90–37,025° N, contexte autour de Tabarka et de ses forêts occidentales,
non un périmètre mesuré de Melloula. Le 12 précède les incendies signalés dès
le 18 juillet ; le 27 suit les épisodes du 24. L'attribution de toute la
variation à un unique événement n'est pas établie.

Six fenêtres par date sont préservées : rouge, vert, bleu, NIR, SWIR22 et SCL.
NIR et RGB sont moyennés vers la grille SWIR de 20 m ; SCL est rééchantillonné
au plus proche. Les deux dates ont exactement le même CRS, transform et shape.
Les classes terrestres SCL 4/5 sont conservées ; la mer et les autres classes
sont exclues du dNBR. Les classes nuage/ombre/neige couvrent respectivement
0,00 % et 0,146 % de la fenêtre ; la couverture terrestre valide commune est
44,19 % de la fenêtre totale. Ces pourcentages n'excluent pas toute brume résiduelle.

Le catalogue legacy Earth Search signale `earthsearch:boa_offset_applied: true`
pour les deux scènes, malgré un offset asset de -0,1. Les DN des COG sont
convertis par ×0,0001 sans soustraire une deuxième fois l'offset BOA ; voir
[l'incident documenté par le fournisseur](https://github.com/Element84/earth-search/issues/9).
La figure montre une différence visuelle de végétation/sol à l'ouest de Tabarka,
avec baisse du NBR. Aucun seuil de superficie ou de sévérité n'est appliqué.

![Paire Sentinel-2 et changement descriptif](../artifacts/tunisia_case_2023/sentinel2/before_after.png)

Le [catalogue public Earth Search](https://earth-search.aws.element84.com/v1)
fournit les identifiants, acquisitions et URLs des bandes. La
[chronologie publiée le 19 juillet](https://www.thenationalnews.com/mena/tunisia/2023/07/19/wildfires-break-out-in-tunisian-northwestern-city-as-extreme-hot-weather-continues/)
situe un départ dans la forêt de Melloula le 18 juillet. Les métadonnées sources,
SHA-256, règles radiométriques et comptes SCL sont enregistrés dans
`artifacts/tunisia_case_2023/sentinel2/evidence.json` et `catalog.json`.

## Ce qui reste pour la clôture complète

L'élément visuel avant/après et le contrôle automatisé SCL sont maintenant
fournis. Restent la revue indépendante de l'identité et de l'étendue des
événements, et une comparaison quantitative adaptée à la cible feu actif et
à la grille du modèle. Les fenêtres COG n'équivalent pas à une archive SAFE
complète. Aucune précision terrain ou nouvelle performance de prévision
sur un incendie tunisien indépendant n'est revendiquée.

Reproduction :

```powershell
python scripts/export_protocol_forecast.py --model convlstm --date 2023-07-26 --output-dir artifacts/tunisia_case_2023
python scripts/build_tunisia_independent_case.py
```
