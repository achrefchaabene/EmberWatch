# WildfireSpreadTS: exécution Kaggle GPU

État actuel : **les dix expériences et quatre évaluations test ont terminé sur
Kaggle pour fold 0 et seed 42**. Voir [les résultats audités](WFTS_FINAL_RESULTS.md)
et [la model card courante](M6_WFTS_MODEL_CARD.md). Les instructions ci-dessous
documentent l'exécution et la reprise ; aucune relance n'est nécessaire pour
clôturer cette configuration. Ce n'est pas une moyenne sur douze folds.

## Démarrage

1. Dans Kaggle, créer un Notebook et utiliser **File → Import Notebook** pour
   importer `notebooks/EmberWatch_WildfireSpreadTS_Kaggle.ipynb`.
2. Activer un accélérateur **GPU** et **Internet** dans les paramètres.
3. De préférence, attacher le ZIP original WildfireSpreadTS comme input et
   renseigner `ARCHIVE` dans la cellule de configuration. Sinon, conserver
   `ARCHIVE = None` : le notebook vérifie l'espace disponible avant tout téléchargement.
4. Conserver `MAX_NEW_EXPERIMENTS = 1` pour le mode par étapes. Utiliser
   **Save Version → Save & Run All** pour lancer une exécution en arrière-plan.
   Vérifier ensuite son statut et la présence des fichiers dans **Output**.
5. Télécharger `EmberWatch_WFTS_recovery.zip` après une étape partielle, ou
   `EmberWatch_WFTS_results.zip` uniquement après le benchmark complet.
6. Pour l'étape suivante, attacher les outputs de la version précédente avec
   **Add Input**, et renseigner `RESTORE_FROM` (dossier contenant `fold_0`)
   ou `RESTORE_ZIP` (archive recovery). Les fichiers sont copiés dans le
   répertoire de travail avant la reprise. Ne pas changer les paramètres
   scientifiques entre les étapes.

Ce mode traite une nouvelle expérience de validation par exécution ; les
expériences complètes sont réutilisées. Après la dernière, le programme effectue
le test des modèles retenus. Une étape partielle n'est jamais étiquetée comme
un benchmark complet. Les identifiants de version Kaggle et leur statut ne sont
pas automatiquement contrôlés par notre programme : vérifier les outputs
effectivement sauvegardés, et conserver une copie téléchargée.

Le notebook contient le code du projet : aucun accès au repository privé ou
token GitHub n'est nécessaire. Un accès Kaggle authentifié n'est pas configuré
dans l'environnement local actuel ; l'exécution GPU n'a donc pas été soumise
automatiquement.

## Ressources et reprise

Le ZIP fait 48 359 369 821 octets. Le téléchargement exige cette place plus
8 Gio de réserve. Le lecteur décompresse uniquement les TIFF consultés en RAM,
avec un cache plafonné à 256 Mio ; il ne crée pas une copie décompressée du dataset.
La mémoire des tenseurs d'une scène et du modèle s'ajoute au cache. L'inférence
par tuiles limite la mémoire GPU. La lecture ZIP reste sensiblement plus lente
que la préparation HDF5 des auteurs : une session Kaggle peut ne pas suffire.

Les expériences terminées sont réutilisées si les empreintes configuration,
code et statistiques correspondent. À chaque epoch terminée, `last.pt` sauvegarde
les poids courants, le meilleur modèle, l'optimizer, l'early stopping, l'historique
et les états aléatoires Python/NumPy/PyTorch/CUDA. Une reprise repart de l'epoch
suivante ; une epoch interrompue avant son checkpoint recommence. Le nombre de
GPU doit être identique pour restaurer les états CUDA. La reproductibilité GPU
reste limitée par les opérations non déterministes signalées par PyTorch.

**Un checkpoint local ne survit pas à la suppression de la session.** Il faut
une version Kaggle dont les outputs ont réellement été conservés, ou une copie
téléchargée. Un job interrompu avant la fin peut ne pas publier ses outputs.
Le ZIP de données reste dans `/kaggle/temp` : il faut le télécharger à nouveau
dans une nouvelle session s'il n'a pas été attaché comme input persistant.
Les checkpoints du code antérieur ne sont pas automatiquement migrés : ne pas
mélanger les dossiers de versions de code différentes.

## Protocole enregistré

Configuration : `configs/wfts_kaggle.json`.

| Élément | Décision |
|---|---|
| Fold initial | 0 : train 2018–2019, validation 2020, test 2021 |
| Répétition initiale | seed 42 ; un fold/seed ne constitue pas une moyenne 12-fold |
| Baselines | persistence, LR pixel équilibrée, U-Net 2D dernier jour |
| Modèle temporel | U-Net spatial avec ConvLSTM au bottleneck |
| Étude temporelle | 1, 2, 3, 5 jours, BCE fixée |
| Étude pertes | BCE, focal α=.75 γ=2, Dice, Tversky α=.3 β=.7 ; 5 jours fixés |
| Budget commun | 30 epochs maximum, patience 5, Adam .001, batch 4, largeur 16 |
| Domaine commun | mêmes cibles ayant 5 observations journalières consécutives |
| Calibration | moitié des événements de l'année validation, hash SHA256 stable |
| Sélection | autre moitié des événements validation ; checkpoint, choix du modèle et seuil F1 |
| Test | année réservée ; seulement les 3 baselines et le modèle temporel choisi |
| Métriques | AP/F1/precision/recall, Brier, ECE, 15 bins de fiabilité |

La LR est ajustée sur au maximum un million de pixels : échantillonnage uniforme
de 512 pixels par scène d'entraînement, puis plafond global. Ce n'est pas une
régression ajustée sur tous les pixels. Les probabilités sont regroupées dans
65 536 bins pour des métriques à mémoire bornée : **AP, Brier et ECE sont
quantifiées**, et doivent être présentées comme telles. Une amélioration minime
nécessite une vérification plus fine avant de conclure au critère d'acceptation.

Le lissage de Platt contraint la pente à être non négative. Un modèle sans
information peut donc produire une probabilité constante après calibration ;
cela est un résultat défavorable, pas une raison de changer les données test.
La persistence reste non calibrée pour conserver sa signification de référence.

## Comparabilité avec les publications

Le dataset, les années de folds et les statistiques d'entraînement viennent du
[repository des auteurs](https://github.com/SebastianGer/WildfireSpreadTS),
commit `f62dc49f2c2a6d249c071533ae5340c0d01bfb95`.
Les valeurs numériques sont extraites par AST sans exécuter le fichier téléchargé.
La [distribution originale](https://zenodo.org/records/8006177) est vérifiée par
taille et MD5 avant exécution dans le notebook, et attribuée à Gerard et al.
(2023), licence CC-BY-4.0.

Ce benchmark de projet ne reproduit pas exactement les scores de l'article.
Différences : U-Net compact au lieu de ResNet18, ConvLSTM au bottleneck,
sin+cos pour les 3 angles (correction signalée par les auteurs en février 2026),
43 canaux au lieu de 40, crops uniformes sans augmentation directionnelle,
validation déterministe sur scènes entières recadrées au multiple de 32,
partition événementielle pour calibration, cibles communes aux 4 contextes,
budget propre au projet, LR échantillonnée et métriques quantifiées.
L'inférence utilise des tuiles de 256 pixels avec halo de 64 ; son effet de bord
éventuel doit être signalé, particulièrement pour la récurrence temporelle.

Ne pas construire de fausses séquences en juxtaposant des records NDWS : NDWS
sert aux comparaisons à un jour ; WildfireSpreadTS fournit les séries réelles.
Les scores Tunisie sur grille 0.25° ne remplacent aucun de ces benchmarks.

## Livrables attendus après exécution

Pour chaque fold/seed : `config.json`, `splits.json`, `validation_study.json`,
historiques/poids des modèles, calibrations, `test_results.json`, `status.json`.
Le dernier n'existe que lorsque tous les modèles test prévus ont été évalués.
Le notebook vérifie tous les fold/seeds demandés avant de fabriquer l'archive finale.
Une expérience valide peut échouer à battre persistence/LR : il faut publier
ce résultat, pas reconfigurer le modèle à partir du test.

À intégrer ensuite au rapport : tableau principal AP/F1, courbes de calibration,
deux tableaux d'ablation séparés (jours et pertes), ressources/temps, limites,
et conclusion explicite sur les critères M6. Les ablations des groupes de
canaux et la documentation complète des incidents Tunisie restent des tâches
distinctes ; le notebook actuel ne les déclare pas terminées.
