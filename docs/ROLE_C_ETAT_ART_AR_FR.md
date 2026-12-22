# État de l’art ciblé Role C / مراجعة علمية للجزء C

Version du 16 décembre 2026. Revue narrative ciblée, non systématique : jeux de données, modèles spatio-temporels, déséquilibre et calibration. Les sources primaires ci-dessous ont été consultées ; cette contribution couvre le forecasting et la géomatique, pas la totalité de la littérature M2/M3 du groupe.

هذه مراجعة موجّهة لاختيار المنهج وتفسير حدوده، وليست بحثًا شاملًا في كل المنشورات. نميّز بين وصف الدراسة الأصلية، اختيارنا الهندسي، ونتائج مشروعنا.

## 1. Cibles et jeux de données / الأهداف والبيانات

**Huot et al. (2022), Next Day Wildfire Spread [R1].** Le jeu aligne feu et covariables spatiales pour une cible au lendemain ; l’étude confronte modèle neuronal, régression logistique et random forest. Dans EmberWatch, NDWS sert à établir des références de départ, sans remplacer l’évaluation multi-jours. Une qualité de détection satellitaire ne constitue pas une prévision physique du front de flammes.

تجمع NDWS النار والطقس والغطاء والتضاريس على شبكة مكانية. أهم فائدة لنا هي اختبار مرجع بسيط قبل نموذج معقّد. اختلاف البيانات والهدف يمنع مقارنة أرقام NDWS وWFTS وكأنها مسابقة واحدة.

**Gerard, Zhao et Sullivan (2023), WildfireSpreadTS [R2].** La cible est le feu actif à 24 h. Le benchmark compare persistence, LR et architectures spatiales/temporelles avec validation croisée annuelle. Notre benchmark à fold unique ne reproduit pas cette moyenne.

قيمة WFTS هي تسلسل الأيام. استخدمناه لاختبار الذاكرة الزمنية، مع توثيق فروق البروتوكول وعدم ادّعاء إعادة نتائج الدراسة كاملة.

**Kondylatos et al. (2023), Mesogeos [R3].** Le datacube méditerranéen harmonise des facteurs à 1 km/jour et distingue danger à court terme et estimation de surface finale. Danger avant ignition, feu actif du lendemain et surface finale sont trois cibles différentes. Mesogeos est une piste du Stage 2 ; aucune expérience Mesogeos n’a été réalisée dans notre bilan.

مرجع المتوسط مهم لمناقشة النقل الجغرافي. لكنه لا يثبت وحده صلاحية موديل أمريكي لتونس، ولا يسمح باستنتاج AUROC/AUPRC لم نحسبهما. لا نضيف تدريبًا جديدًا لمجرّد ملء جدول.

## 2. Espace, mémoire et attention / المكان والذاكرة والانتباه

**Ronneberger, Fischer et Brox (2015), U-Net [R4].** L’encodeur capture le contexte et le décodeur reconstruit une localisation dense grâce aux connexions entre échelles. L’application originale est biomédicale ; sa structure motive notre baseline spatiale sans prétendre que le modèle original était un prédicteur d’incendie.

U-Net مرجع لاختبار أثر الجوار المكاني. في مشروعنا تستعمل آخر يوم فقط؛ هذا يجعلها مقارنة مفيدة مع إضافة الذاكرة الزمنية، دون ضمان تطابق سعة النموذجين.

**Shi et al. (2015), ConvLSTM [R5].** Des convolutions remplacent les transformations d’un LSTM afin de conserver une structure spatiale dans l’état récurrent. L’article traite le nowcasting de pluie. Le principe motive notre cellule temporelle, sans transporter les performances météorologiques vers les feux.

الذاكرة تحفظ علاقة الأيام مع المكان. موديلنا يجمع U-Net صغيرة مع ConvLSTM في bottleneck؛ ليس نسخة مطابقة لبنية كل دراسة تسمّي موديلها ConvLSTM.

**Sainte Fare Garnot et Landrieu (2021), U-TAE [R6].** L’attention temporelle offre une autre agrégation des séries satellite. Le travail porte sur segmentation panoptique agricole, pas directement sur prévision d’incendie. UTAE est une alternative argumentée ; elle n’a pas été entraînée dans EmberWatch.

الانتباه يمكنه وزن التواريخ بدل المرور المتكرر، لكنه يحتاج تجربة مستقلة عادلة. لا نقول إننا استعملنا UTAE لمجرّد وجودها في cahier des charges.

## 3. Classes rares et probabilités / الفئات النادرة والاحتمالات

**Lin et al. (2017), Focal Loss [R7].** Focal réduit le poids des exemples faciles dans une classification dense déséquilibrée. Notre choix alpha=0,75 et gamma=2 est un réglage de projet. Son AP inférieure à BCE ne réfute pas l’article ; elle décrit ce réglage, cette architecture et ces données.

تغيير loss هدفه اختبار التعلّم مع قلة بكسلات النار. عدم نجاح focal عندنا ليس حكمًا عامًا عليها. الاختيار حسب validation لا حسب test.

**Milletari, Navab et Ahmadi (2016), V-Net/Dice [R8] ; Salehi, Erdogmus et Gholipour (2017), Tversky [R9].** Dice optimise un recouvrement ; Tversky pondère différemment faux positifs et faux négatifs. Les deux références viennent de segmentation médicale. Notre coefficient de lissage et les poids 0,3/0,7 sont explicités dans le code ; leurs échecs observés sont conservés.

دوال التداخل ليست علاجًا مضمونًا لكل عدم توازن. يلزم تحليل الاستقرار والمعايرة، لا إخفاء النتائج السلبية أو إعادة ضبط النموذج على الاختبار النهائي.

**Guo et al. (2017), calibration [R10].** Une probabilité peut être mal calibrée malgré une bonne classification. L’étude examine le post-traitement, dont temperature scaling. EmberWatch applique une calibration Platt binaire distincte avec pente et intercept, ajustée sur événements calibration.

المعايرة تتعلّق بمعنى الاحتمال وليست ترتيب AP وحده. لا نساوي طريقتنا تلقائيًا بـtemperature scaling، ولا نعتبر ECE صغيرة ضمانًا لكل موقع أو فترة.

## 4. Positionnement d’EmberWatch / موقع عملنا من الدراسات

Le choix progressif persistence → LR → U-Net → U-Net+ConvLSTM permet d’évaluer continuité, relation par pixel, contexte spatial et mémoire. Le gain test sur U-Net reste petit ; aucune significativité ni supériorité universelle n’est démontrée. La permutation décrit une dépendance du modèle, non une causalité physique. Les données Tunisiennes impliquent un autre modèle et une autre grille.

تعليل الاختيار هو اختبار فرضيات بسيطة ثم زيادة التعقيد تدريجيًا. النتيجة الأساسية تخص البروتوكول المنفّذ. لا نقارن رقم fold واحدة بمتوسط منشور، ولا نقدّم التغيّر النباتي في صورة تونس كحقيقة نار نشطة يومية.

Pour M5, coordonnées officielles, modèle optique et DEM sont des composants, pas une preuve d’exactitude. Les documents Copernicus et Skadi fixent formats/datums ; l’annotation indépendante fixe la référence de test. Acquérir un deuxième DEM ne remplace ni contrôle de pose ni mesure terrain.

## Références primaires / المراجع الأصلية

- **R1** Huot, F., Hu, R. L., Goyal, N., Sankar, T., Ihme, M., Chen, Y.-F. (2022). *Next Day Wildfire Spread*. IEEE TGRS. DOI 10.1109/TGRS.2022.3192974. [Version auteurs](https://arxiv.org/abs/2112.02447).
- **R2** Gerard, S., Zhao, Y., Sullivan, J. (2023). *WildfireSpreadTS: A dataset of multi-modal time series for wildfire spread prediction*. NeurIPS Datasets and Benchmarks. [Article, §4–5](https://papers.nips.cc/paper_files/paper/2023/file/ebd545176bdaa9cd5d45954947bd74b7-Paper-Datasets_and_Benchmarks.pdf), [code auteurs](https://github.com/SebastianGer/WildfireSpreadTS).
- **R3** Kondylatos, S., Prapas, I., Camps-Valls, G., Papoutsis, I. (2023). *Mesogeos: A multi-purpose dataset for data-driven wildfire modeling in the Mediterranean*. NeurIPS Datasets and Benchmarks. [Présentation des auteurs](https://orionlab.space.noa.gr/mesogeos/).
- **R4** Ronneberger, O., Fischer, P., Brox, T. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. [Article](https://arxiv.org/abs/1505.04597).
- **R5** Shi, X., et al. (2015). *Convolutional LSTM Network: A Machine Learning Approach for Precipitation Nowcasting*. NeurIPS 28. [Article](https://arxiv.org/abs/1506.04214).
- **R6** Sainte Fare Garnot, V., Landrieu, L. (2021). *Panoptic Segmentation of Satellite Image Time Series with Convolutional Temporal Attention Networks*. ICCV. [Article](https://arxiv.org/abs/2107.07933).
- **R7** Lin, T.-Y., Goyal, P., Girshick, R., He, K., Dollár, P. (2017). *Focal Loss for Dense Object Detection*. ICCV. [Article](https://arxiv.org/abs/1708.02002).
- **R8** Milletari, F., Navab, N., Ahmadi, S.-A. (2016). *V-Net: Fully Convolutional Neural Networks for Volumetric Medical Image Segmentation*. [Article](https://arxiv.org/abs/1606.04797).
- **R9** Salehi, S. S. M., Erdogmus, D., Gholipour, A. (2017). *Tversky loss function for image segmentation using 3D fully convolutional deep networks*. [Article](https://arxiv.org/abs/1706.05721).
- **R10** Guo, C., Pleiss, G., Sun, Y., Weinberger, K. Q. (2017). *On Calibration of Modern Neural Networks*. ICML, PMLR 70:1321–1330. [Article](https://proceedings.mlr.press/v70/guo17a.html).

Méthode : lecture ciblée des notices/résumés primaires, du protocole WFTS et des documents produits ; comparaison avec notre code et les résultats préservés. Pas de revue systématique, de résultat SOTA nouveau ni d’expériences empruntées à d’autres auteurs comme si elles étaient les nôtres.
