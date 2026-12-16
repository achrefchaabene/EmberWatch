# Recette Role C et scénario de démonstration

## Mise à jour après réceptions du 16 décembre

Une vraie détection M2 est maintenant intégrée à l'API/UI locale en mode
bearing-only : bouton Fairview, mapping direct v1, source et confirmation
humaine conservées. La charge et l'analyse ont été observées dans le navigateur.
17 contrôles API et 87 tests Python passent. L'étape « attendre une sortie réelle »
ci-dessous est donc historique ; la pose/contact sol et la recette du dashboard
commun restent ouvertes. Les annotations AI/PeakFinder reçues restent pending.
Voir `ROLE_C_START_HERE_AR_FR.md` et `scripts/verify_role_c_ready.py`.

Version du 15 décembre 2026. Ce plan distingue les résultats déjà préservés des
tests communs qui restent à exécuter. Il n'annonce pas une nouvelle exécution API.

## Parcours de démonstration

1. Présenter WFTS : cinq jours observés, lendemain prédit, modèle et seuil gelés.
   Afficher les quatre références test et les limites fold 0 / seed 42.
2. Afficher la permutation de groupes et une saliency ; préciser 24 scènes de
   selection 2020 et l'absence de conclusion causale. Ne pas remplacer les
   chiffres du test par ceux de cet échantillon.
3. Afficher la paire Sentinel-2 du 12/27 juillet et le replay tunisien séparé.
   Expliquer feu actif versus surface brûlée cumulée, et grille 0,25° versus
   bandes satellite 10/20 m. Le cas appartient à la période de sélection.
4. Montrer la caméra et une fixture M5 explicitement synthétique. Présenter
   bearing, intersection conditionnelle et enveloppe de sensibilité.
5. Après réception d'une vraie sortie Role A compatible, refaire le parcours
   détection → POST M5 → API/dashboard Role B en sauvegardant requête/réponse.

## Critères observables

| Test | Entrée / action | Résultat attendu | Situation actuelle |
|---|---|---|---|
| Provenance WFTS | SHA-256 checkpoint vs analysis.json | Identité des poids | Vérifié localement lors de la réception |
| Analyse figée | status, scènes, répétitions | completed, 24, 3 ; selection only | Vérifié dans le résultat reçu |
| Paire satellite | dates, CRS, transform, shape, SCL | même grille ; sources et masques conservés | Acquis et contrôlé, comparaison descriptive |
| Forecast carte | COG et manifest fournis | date/unité/CRS corrects ; NoData masqué | Recette commune Role B à exécuter |
| M5 valide | caméra bh-n-mobo-c, 3072×2048, box et base explicite | direction ; terrain si DEM ; field_validated false | Fixture locale existante ; sortie réelle attendue |
| Caméra inconnue | autre camera_id | rejet explicite, aucune pose réutilisée | Test logiciel existant ; recontrôler dans API intégrée |
| Coordonnées détection | box originale ou inverse du tiling | box et point ramenés à l'image originale | À vérifier avec Role A |
| Base de fumée | point fourni indépendamment du sommet du panache | point à l'intérieur de la box | À vérifier sur exemple réel |
| Sans DEM | indisponibilité contrôlée du DEM | bearing_only ; pas de point inventé | À vérifier dans déploiement Role B |
| Enveloppe M5 | perturbations indiquées | sensibilité, pas confiance ; confidence_level null | À préserver dans le dashboard |
| Référence angulaire | repères indépendants non utilisés en calibration | erreurs par repère ; critère ≤2° discuté | Données indépendantes manquantes |
| Référence terrain | WGS84 mesuré indépendamment | médiane/p90 et échecs d'intersection | Données indépendantes manquantes |

## Preuves à conserver après intégration

Conserver version Git, date d'exécution, identifiant caméra/image, transformations
des coordonnées, requête/réponse JSON, sources du DEM, captures du dashboard et
résultat de chaque critère. Un test non exécuté est marqué « non exécuté » et
ne devient pas « passé » à partir d'une capture de fixture.

Les références M5 ne doivent pas être des points calculés par le modèle lui-même.
La réussite de la démo logicielle ne ferme pas la validation terrain.
