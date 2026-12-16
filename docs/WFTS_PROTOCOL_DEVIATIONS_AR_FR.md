# WFTS — écarts de protocole et décision proposée

16 décembre 2026. Le point C03 reste PARTIEL : documenter un écart ne signifie pas obtenir l’accord de l’encadrant. Aucun entraînement ou réglage supplémentaire n’a été exécuté.

## Référence et réalisation

La publication Gerard et al. (2023), §4–5, emploie une validation annuelle à 12 folds, AdamW/10k steps et des architectures/losses propres aux modèles : ResNet18 U-Net/Dice, ConvLSTM/Jaccard et UTAE/cross-entropy pondérée. [Source primaire](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf).

الدراسة الأصلية تقارن متوسط تقسيمات سنوية وبنى وتدريب مختلفين. لذلك نتيجة المشروع لا تمثّل إعادة رقمية مطابقة ولا تفوّقًا على متوسط منشور.

| Aspect | Notre réalisation vérifiable | Conséquence |
|---|---|---|
| Années | fold 0 : 2018–2019 train, 2020 validation, 2021 test ; seed 42 | Pas d’incertitude inter-années/graines |
| Cibles | domaine commun admissible à 5 jours, y compris train ; dates consécutives imposées | Comparaisons internes alignées ; moins de cibles train pour courts contextes |
| Architecture | U-Net compacte width 16 ; ConvLSTM uniquement au bottleneck, skips dernier jour | Les noms de familles ne signifient pas modèles identiques aux auteurs |
| Optimisation | Adam 0,001, max 30 epochs, patience 5, sélection AP | Budget et règle de sélection différents |
| Loss | BCE/Focal/Dice/Tversky pour notre cellule temporelle | Étude interne contrôlée, pas recherche des hyperparamètres de chaque architecture |
| Validation | événements répartis calibration/selection par hash | Moins d’événements pour sélectionner, calibration séparée du test |
| Prétraitement | 43 canaux, sin+cos ; catégories ; statistiques train figées | Informations et dimension diffèrent ; pas de transfert direct des poids auteurs |
| Train/inférence | crops uniformes 128 ; scènes centrées multiples de 32 ; tiles 256 halo 64 | Dépendance au découpage et aux bords ; offsets à conserver pour cartographie |
| LR | sklearn sur au plus 1 million de pixels échantillonnés | Solveur, objectif et échantillonnage propres au projet |
| Mesures | histogrammes 65 536 bins, métriques pooled pixels ; seuil choisi en selection | AP quantifiée, pas macro-événement ; ne pas comparer un score arrondi hors protocole |

Sources de réalisation : `src/benchmarks/wfts.py`, `src/benchmarks/models.py`, `scripts/run_wfts_benchmark.py`, `artifacts/wfts_final/fold_0/seed_42/config.json` et model card.

## Décision prête à examiner / قرار جاهز للمراجعة

**Proposition non approuvée :** accepter le benchmark comme comparaison interne documentée sur un fold publié, en maintenant les écarts au rapport et sans prétendre reproduire le score de l’article. Le critère « dépasse persistence/LR » est mesuré pour ce domaine ; le critère « même protocole » n’est pas intégralement satisfait.

المقترح هو قبول المقارنة الداخلية ضمن نطاقها مع ذكر الاختلافات. لا ندّعي وجود موافقة مشرف لم تصل، ولا نغيّر العقد الرسمي أو النتائج بأثر رجعي.

Si une reproduction stricte est exigée : créer un protocole séparé, figer architectures/optimiseur/steps/prétraitement/partitions selon les auteurs et publier les folds requis. Ne pas retoucher le modèle courant pour maximiser le score test déjà connu. Le test 2021 ayant été inspecté, il ne redevient pas aveugle par relance.

Record de décision : état **pending_supervisor_review** ; approbateur/date **non fournis** ; option de réplication **non exécutée**. Cette fiche constitue le travail de préparation, pas l’approbation finale.
