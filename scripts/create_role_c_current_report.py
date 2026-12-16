"""Current bilingual Role C report, generated from preserved evidence."""
import json
from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

ROOT=Path(__file__).resolve().parents[1]

def main():
    doc=Document();sec=doc.sections[0]
    sec.page_width=Inches(8.5);sec.page_height=Inches(11)
    sec.top_margin=sec.bottom_margin=Inches(.75)
    sec.left_margin=sec.right_margin=Inches(.8)
    for name,size in [('Normal',12),('Title',18),('Heading 1',15),('Heading 2',13)]:
        st=doc.styles[name];st.font.name='Times New Roman';st.font.size=Pt(size)
        st.font.color.rgb=RGBColor(0,0,0)
        st.element.get_or_add_rPr().get_or_add_rFonts().set(qn('w:cs'),'Times New Roman')
        st.paragraph_format.space_after=Pt(6);st.paragraph_format.line_spacing=1.1
    for n in doc.styles.element.xpath('.//w:pBdr'):n.getparent().remove(n)
    footer=sec.footer.paragraphs[0];footer.alignment=1
    footer.add_run('EmberWatch — Role C — 15 décembre 2026 — ')
    field=OxmlElement('w:fldSimple');field.set(qn('w:instr'),'PAGE');footer._p.append(field)
    def p(t,ar=False):
        x=doc.add_paragraph(t)
        if ar:
            x.alignment=2;b=OxmlElement('w:bidi');x._p.get_or_add_pPr().append(b)
            for r in x.runs:
                b=OxmlElement('w:rtl');r._r.get_or_add_rPr().append(b)
        return x
    def title(t,new=True):
        if new:doc.add_page_break()
        doc.add_heading(t,0 if not new else 1)
    def link(para,label,url):
        from docx.opc.constants import RELATIONSHIP_TYPE as RT
        rel=para.part.relate_to(url,RT.HYPERLINK,is_external=True)
        h=OxmlElement('w:hyperlink');h.set(qn('r:id'),rel)
        run=OxmlElement('w:r');txt=OxmlElement('w:t');txt.text=label
        run.append(txt);h.append(run);para._p.append(h)
    def table(headers,rows):
        t=doc.add_table(rows=1, cols=len(headers));t.style='Light Shading Accent 1'
        for c,v in zip(t.rows[0].cells,headers):c.text=str(v)
        repeat=OxmlElement('w:tblHeader');t.rows[0]._tr.get_or_add_trPr().append(repeat)
        for row in rows:
            for c,v in zip(t.add_row().cells,row):c.text=str(v)
        for row in t.rows:
            for c in row.cells:
                for para in c.paragraphs:
                    for run in para.runs:run.font.size=Pt(10)
    analysis=json.loads((ROOT/'artifacts/wfts_explanations_final/analysis.json').read_text())
    sentinel=json.loads((ROOT/'artifacts/tunisia_case_2023/sentinel2/evidence.json').read_text())
    title('EmberWatch — Bilan actuel du Role C',False)
    p('Rapport arabe / français — Achref — 15 décembre 2026')
    p('خدمتي هي تجهيز وتقييم التوقّع الزمني، معايرة الاحتمالات، دراسة تونس، وحساب اتجاه وموقع محتمل من كاميرا. نوفّر النتائج والعقود للفريق باش يدمجهم في المنصّة.',True)
    p('Le benchmark WFTS, les études jours/pertes et l’analyse explicative échantillonnée sont terminés. Une paire Sentinel-2 appariée complète maintenant la preuve visuelle tunisienne. La validation terrain de M5 et l’intégration finale d’équipe restent ouvertes.')
    table(['Élément','État et portée'],[
        ['Benchmark WFTS','10 expériences validation, 4 modèles test ; fold 0 / seed 42'],
        ['Modèle choisi','ConvLSTM 5 jours BCE ; AP test 0,581827 ; F1 0,578250'],
        ['Explications','24 scènes selection 2020 ; 3 répétitions ; poids vérifiés'],
        ['Cas tunisien','Replay et preuve UNOSAT ; fenêtres Sentinel-2 12/27 juillet'],
        ['M5','Calculs et adaptateur disponibles ; critère ≤2° non établi'],
        ['Plateforme','Audit annoncé par Ghofrane ; intégration non confirmée']])
    p('Ce document actualise les rapports de novembre sans les remplacer comme archives. Il constitue une contribution au rapport collectif, pas le D6 complet de 30–45 pages.')
    p('Sources locales : docs/M6_WFTS_MODEL_CARD.md ; artifacts/wfts_final ; artifacts/wfts_explanations_final ; artifacts/tunisia_case_2023. Les chiffres sont distingués par population et période.')
    title('Données, modèles et protocole')
    p('WildfireSpreadTS : Gerard et al. (2023), Zenodo 8006177, CC-BY-4.0. Archive originale de 48 359 369 821 octets ; MD5 dc1a04e63ccc70037b277d585b8fe761. Train 2018–2019, calibration/selection par événement en 2020, test réservé 2021. Une seule fold et une seule seed, sans moyenne sur 12 folds.')
    p('Baseline معناها طريقة مرجعية نقارنوا بيها: persistence تفترض استمرار النار؛ LR مرجع إحصائي بسيط؛ U-Net تستعمل آخر نهار مع السياق المكاني؛ ConvLSTM تزيد الذاكرة الزمنية. نفس أهداف التقييم تستعمل في المقارنات.',True)
    table(['Modèle','AP test','F1 test'],[
        ['Persistence','0,287397','0,534697'],['Régression logistique','0,361290','0,536181'],
        ['U-Net dernier jour','0,574486','0,573840'],['ConvLSTM 5j BCE','0,581827','0,578250']])
    p('Les 23 bandes brutes deviennent 43 canaux encodés. Cinq jours observés prédisent le lendemain. Adam 0,001 ; batch 4 ; crops 128 ; maximum 30 epochs ; patience 5. Le checkpoint BCE retenu est epoch 15, arrêt epoch 20.')
    table(['Étude validation','AP pour chaque configuration'],[
        ['Jours avec BCE','1j 0,421311 ; 2j 0,434340 ; 3j 0,433016 ; 5j 0,446720'],
        ['Pertes à 5j','BCE 0,446720 ; focal 0,416859 ; Dice 0,226531 ; Tversky 0,002483']])
    p('AP mesure la qualité du classement des probabilités ; F1 combine précision et rappel à un seuil donné. AP et F1 ne sont pas une accuracy. Les gains sur U-Net sont modestes, sans intervalle de confiance.')
    p('Calibration Platt figée : coefficient 1,0943433751710896 ; intercept −0,022194969433637825. Seuil selection 0,2569427490234375. Brier/ECE test calibrés : 0,00191488 / 0,00048969. La comparaison des pertes conserve les échecs de Dice/Tversky, sans réajustement piloté par le test.')
    title('Explications du modèle WFTS')
    p('Le calcul cloud sur CPU est terminé. Les huit fichiers reçus ont un ZIP valide ; le SHA-256 du checkpoint correspond aux poids locaux. Analyse de 24 scènes sur 1682 éligibles en selection 2020, trois permutations par groupe ; aucun nouvel entraînement.')
    p('Avant perturbation : AP %.6f, F1 %.6f, sur %d pixels dont %d positifs. Il s’agit de la référence interne de cette analyse, distincte du baseline persistence et du test 2021.'%(analysis['baseline']['ap'],analysis['baseline']['f1'],analysis['baseline']['pixels'],analysis['baseline']['positives']))
    doc.add_picture(str(ROOT/'artifacts/wfts_explanations_final/group_permutation.png'),width=Inches(6.7))
    p('Figure 1 — Baisse moyenne d’AP après permutation spatiale des groupes, trois répétitions. Source : analysis.json et group_permutation.png reçus.')
    p('الموديل يعتمد برشة على تاريخ النار النشطة: خلط المجموعة هاذي يهبّط AP بحوالي 0.369. تأثير النبات 0.019 والمعطيات الطيفية 0.013 أصغر. النتيجة تصف سلوك الموديل على العيّنة، موش سبب فيزيائي لانتشار الحريق.',True)
    p('Terrain et météo/sécheresse donnent des baisses négatives (−0,008812 et −0,007815) : légère amélioration après perturbation sur cet échantillon. Cela ne prouve pas leur inutilité. Pas d’attribution causale ou de significativité statistique.')
    title('Erreurs et sensibilité locale')
    errors=analysis['scene_errors']
    p('Les sorties conservent les métriques par événement, les erreurs par scène et les strates de vent. Totaux sur les 24 scènes : %d vrais positifs, %d faux positifs, %d faux négatifs.'%tuple(sum(e[k] for e in errors) for k in ['true_positive','false_positive','false_negative']))
    table(['Strate vent','AP','F1','Positifs'],[[k,'—' if v['ap'] is None else f"{v['ap']:.4f}",f"{v['f1']:.4f}",v['positives']] for k,v in analysis['wind_pixel_strata'].items()])
    doc.add_picture(str(ROOT/'artifacts/wfts_explanations_final/saliency_0.png'),width=Inches(6.7))
    p('Figure 2 — Un des trois crops centraux analysés par gradient × entrée du logit moyen. Ce premier crop a une cible sans positif ; il illustre une sensibilité de prédiction, pas une détection réussie. Source : saliency_0.png ; deux autres cartes sont conservées.')
    p('الـsaliency تورّي وين الحساب حسّاس داخل crop. ما تعتبرش localisation مؤكّدة للنار ولا تفسير سببي. عدد البكسلات الإيجابية proxy لنشاط المشهد، موش مساحة محروقة مستقلة.',True)
    p('Les strates ne partagent pas nécessairement les mêmes événements et effectifs. L’échantillon ne représente qu’environ 1,4 % des scènes éligibles. Vent imputé non vérifié indépendamment, couverture événementielle incomplète et absence d’intervalles restent des limites.')
    title('Tunisie : preuve satellite avant / après')
    p('Le replay tunisien utilise un autre ConvLSTM : 20 variables, trois jours, grille 0,25°. Il prédit le 27 juillet depuis le 26. Il appartient à la période de sélection 2023 H2 et ne constitue pas un test aveugle. Ne pas échanger ses poids avec ceux de WFTS.')
    p('Paire Sentinel-2 L2A, même tuile 32SMF et mêmes limites 8,60–8,85° E / 36,90–37,025° N : 12 juillet avant la séquence d’incendies documentée dès le 18, puis 27 juillet après les épisodes du 24. La comparaison couvre un contexte, sans attribuer chaque changement à un unique incendie.')
    doc.add_picture(str(ROOT/'artifacts/tunisia_case_2023/sentinel2/before_after.png'),width=Inches(6.7))
    p('Figure 3 — RGB à échelle fixe et NBR avant moins après. Fenêtres natives COG sauvegardées ; masque SCL commun ; aucune conversion du dNBR en superficie brûlée ou score du modèle.')
    for scene in sentinel['scenes']:
        p('%s : nuages/ombres/neige SCL dans la fenêtre %.2f %% ; pixels terrestres SCL 4/5 avec bandes valides %.2f %%.'%(scene['id'],scene['aoi_cloud_shadow_snow_percent'],scene['aoi_valid_land_scl_4_5_percent']))
    p('La différence NBR exploite NIR et SWIR avec DN × 0,0001 : offset BOA déjà appliqué dans ces COG, sans double soustraction. Les ombres, nuages et classes incertaines sont exclus ; brume et fumée résiduelles restent possibles. La comparaison commune conserve 44,19 % de la fenêtre, principalement terrestre ; la mer est exclue. Le changement visible est descriptif, sans vérité terrain ni seuil de sévérité validé.')
    p('الصورة بعد الحريق تنجم تورّي أثر احتراق حتى كي FIRMS ما ترصدش نار نشطة في النهار نفسه. لذلك ما نقارنوش مساحة محروقة متراكمة مع label نار نشطة كأنهم نفس الهدف.',True)
    title('Tunisie : portée et provenance')
    p('UNOSAT produit 3647, observation Sentinel-2 du 27 juillet à 10:20 UTC, publiée le 28 : environ 29 km² potentiellement brûlés sur toute la zone analysée de 2800 km² Tabarka/El Krib. Analyse préliminaire non validée terrain. Ce chiffre n’est pas une surface attribuée à notre petite fenêtre.')
    p('Le contexte large FIRMS contient 23 détections le 24, 72 le 25, 2 le 26 et zéro le 27. Les 19 cellules éligibles du replay ont zéro positif et zéro alerte le 27. Une absence de positifs ne permet pas de calculer une AP d’événement ou de conclure à une prévision parfaite.')
    p('La paire complète l’élément visuel avant/après, sans validation pixel à pixel des prévisions à 0,25°. La revue quantitative et indépendante de l’événement reste ouverte. Les fenêtres de bandes natives sont conservées ; les produits SAFE complets ne sont pas téléchargés.')
    p('Traçabilité : artifacts/tunisia_case_2023/sentinel2/catalog.json ; evidence.json ; douze fenêtres de bandes ; dnbr_context.tif ; before_after.png. Les URLs et SHA-256 sont enregistrés dans evidence.json.')
    for label,url in [
        ('UNOSAT produit 3647','https://unosat.org/products/3647'),
        ('Earth Search Sentinel-2 L2A','https://earth-search.aws.element84.com/v1'),
        ('Copernicus Sentinel-2','https://dataspace.copernicus.eu/data-collections/copernicus-sentinel-missions/sentinel-2'),
        ('The National, 19 juillet 2023 : chronologie du 18 juillet','https://www.thenationalnews.com/mena/tunisia/2023/07/19/wildfires-break-out-in-tunisian-northwestern-city-as-extreme-hot-weather-continues/'),
        ('Earth Search : anomalie documentée de l’offset BOA','https://github.com/Element84/earth-search/issues/9')]:
        link(p('Source : '),label,url)
    p('كملنا المقارنة البصرية بتاريخ ومصدر واضحين. ما زلنا ما أثبتناش دقّة forecast على حريق تونس مستقلّ ولا مساحة محروقة مؤكّدة.',True)
    title('M5, intégration et prochaines actions')
    p('M5 transforme une détection et une base de fumée explicitement fournie en direction, puis en intersection terrain conditionnelle. Caméra supportée : bh-n-mobo-c, image originale 3072 × 2048 ; DEM local Skadi ; portée 10 km. Sans DEM, sortie bearing_only.')
    p('L’enveloppe de 27 perturbations yaw/pitch/hauteur décrit une sensibilité sous hypothèses. Elle n’est pas une région de confiance. field_validated reste false ; le critère ≤2° n’est pas établi.')
    table(['Responsable','Suite à réaliser'],[
        ['Achref — Role C','Références indépendantes M5 ; mesurer erreur angulaire et médiane/p90 terrain ; discuter le cas tunisien'],
        ['Mouhib — Role A','Fournir une sortie réelle, coordonnées remises dans l’image originale, caméra et timestamp'],
        ['Ghofrane — Role B','Audit des contrats ; API et dashboard ; accord sur schéma, IDs, CRS et NoData'],
        ['Équipe','Exécuter la chaîne réelle ; rapport D6 collectif ; démonstration et limites affichées']])
    p('Plan de recette prêt dans docs/ROLE_C_ACCEPTANCE_DEMO.md. Une fixture synthétique vérifie les branchements logiciels ; seule une détection réelle compatible et des références indépendantes peuvent fermer les validations correspondantes.')
    p('باش نثبتوا ≤2° يلزم معالم ما استعملناهمش في calibration، ومواقع مرجعية مستقلة. ما ناخذوش إحداثيات حسبها نفس الموديل ونسمّيوها حقيقة أرضية. تدريب WFTS ما يلزمش يتعاود.',True)
    p('Prochain ordre de travail : retour d’audit Role B, exemple réel Role A, recette commune, références M5, puis assemblage du rapport et répétition de la démo. Aucun délai de retour des collègues n’est présumé.')
    p('Preuves principales : docs/ROLE_C_DELIVERY_STATUS.md ; docs/contracts/M5_ALERT_HANDOFF.md ; docs/M6_WFTS_MODEL_CARD.md ; docs/WFTS_EXPLANATIONS.md. Les annonces de résultats M2 et de disponibilité Role B sont des informations de collègues, pas une nouvelle certification faite par ce rapport.')
    path=ROOT/'docs/EmberWatch_Role_C_Actualisation_20261215_AR_FR.docx'
    doc.save(path);print(path)

if __name__=='__main__':main()
