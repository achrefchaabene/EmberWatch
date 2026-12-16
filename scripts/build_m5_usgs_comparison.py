"""Offline image/map comparison with official GNIS records and unreviewed annotations."""
import base64,csv,hashlib,json,math,sys,zipfile
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from src.geospatial.hpwren_terrain import bearing_to

OUT=ROOT/'artifacts/m5_usgs_review'

def main():
    data=json.loads((OUT/'gnis_query.json').read_text())
    profile=json.loads((ROOT/'artifacts/hpwren/boucher_hill_north_profile.json').read_text())
    image=json.loads((ROOT/'artifacts/hpwren/image_manifest.json').read_text())
    refs=[];excluded=[]
    for f in data['features']:
        a=f['attributes'];points=f['geometry']['points']
        row={'gnis_id':a['gaz_id'],'name':a['gaz_name'],'feature_class':a['gaz_featureclass'],
             'source_url':f"https://edits.nationalmap.gov/apps/gaz-domestic/public/gaz-record/{a['gaz_id']}",
             'coordinate_crs':'EPSG:4269 NAD83','image_match_status':'not_reviewed','accepted':False}
        if a['gaz_name'] not in ['Morgan Hill','Gordon Point','San Jacinto Peak'] or len(points)!=1:
            row['reason']='Not a distinct selected summit target; valley/ridge or camera-site point'
            row['source_points']=points;excluded.append(row);continue
        lon,lat=points[0];row.update(latitude=lat,longitude=lon,
            approximate_bearing_degrees=bearing_to(profile['latitude'],profile['longitude'],lat,lon))
        a1,a2=map(math.radians,[profile['latitude'],lat]);dl=math.radians(lon-profile['longitude'])
        dist=6371008.8*2*math.asin(math.sqrt(math.sin((a2-a1)/2)**2+math.cos(a1)*math.cos(a2)*math.sin(dl/2)**2))
        row.update(approximate_distance_m=dist,position_solver_within_10km=dist<=10000,
            angular_method='Great-circle initial azimuth; NAD83 numbers treated as approximate camera frame',
            coordinate_uncertainty_m=None)
        refs.append(row)
    refs.sort(key=lambda r:r['approximate_bearing_degrees'])
    payload={'date':'2026-12-15','camera':profile,'image':image,'references':refs,
             'excluded_records':excluded,'accepted_reference_count':0,'field_validated':False,
             'datum_note':'GNIS NAD83; HPWREN coordinate datum and site uncertainty unverified. Bearings are approximate, not survey certification.'}
    (OUT/'official_candidates.json').write_text(json.dumps(payload,indent=2))
    with (OUT/'official_candidates.csv').open('w',newline='',encoding='utf-8-sig') as h:
        fields=['gnis_id','name','latitude','longitude','coordinate_crs','approximate_bearing_degrees',
                'approximate_distance_m','source_url','image_match_status','accepted']
        w=csv.DictWriter(h,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(refs)
    def uri(path):return 'data:image/jpeg;base64,'+base64.b64encode(path.read_bytes()).decode()
    maps=[]
    for name in ['local','regional']:
        meta=json.loads((OUT/f'topo_{name}.jpg.json').read_text())
        extent=meta['extent'];assert extent['spatialReference']['wkid'] in [3857,102100]
        def xy(lat,lon):
            x=6378137*math.radians(lon);y=6378137*math.log(math.tan(math.pi/4+math.radians(lat)/2))
            return ((x-extent['xmin'])/(extent['xmax']-extent['xmin'])*1000,
                    (extent['ymax']-y)/(extent['ymax']-extent['ymin'])*1000)
        cx,cy=xy(profile['latitude'],profile['longitude'])
        markers=[f'<circle cx="{cx}" cy="{cy}" r="8" fill="#1565c0"/><text x="{cx+12}" y="{cy+25}">Caméra</text>']
        for r in refs:
            if name=='regional' and r['name']!='San Jacinto Peak':continue
            x,y=xy(r['latitude'],r['longitude'])
            if not 0<=x<=1000 or not 0<=y<=1000:continue
            index=refs.index(r)+1
            markers.append(f'<line x1="{cx}" y1="{cy}" x2="{x}" y2="{y}" stroke="#b71c1c" stroke-width="3"/><circle cx="{x}" cy="{y}" r="9" fill="#b71c1c"/><text x="{x+14}" y="{y-10}">{index}. {r["name"]}</text>')
        title='Sommets proches de la caméra' if name=='local' else 'Direction de San Jacinto Peak'
        maps.append('<section><h2>'+title+'</h2><div class="map"><img alt="USGS Topo '+name+'" src="'+uri(OUT/f'topo_{name}.jpg')+'"><svg viewBox="0 0 1000 1000" preserveAspectRatio="none">'+''.join(markers)+'</svg></div></section>')
    html='''<!doctype html><html lang="fr"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>M5 — image et références USGS</title>
<style>body{font:16px system-ui;max-width:1500px;margin:24px auto;padding:0 18px;color:#17232d;background:#f8fafb}h1{font-size:26px}button,select,input{font:inherit;padding:9px;margin:5px}a{color:#125797}.notice{padding:14px;background:#fff2cc}.maps{display:grid;grid-template-columns:1fr 1fr;gap:20px}.map,.photo{position:relative}.map img,.photo img{display:block;width:100%}.map svg,.photo svg{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.map text{font:bold 24px system-ui;fill:#111;paint-order:stroke;stroke:white;stroke-width:5px;stroke-linejoin:round}.photo{cursor:crosshair}table{width:100%;border-collapse:collapse;background:white}td,th{padding:10px;border-bottom:1px solid #ccd3d8;text-align:left}.scroll{overflow:auto}.status{padding:12px;background:white}footer{margin:30px 0;font-size:14px}@media(max-width:800px){.maps{grid-template-columns:1fr}}</style>
<h1>M5 — Comparaison photo / carte USGS</h1>
<p>Caméra Boucher Hill North, 5 octobre 2026, 20:30:04 UTC. Trois positions officielles GNIS ; aucun appariement image accepté.</p>
<p class="notice">Les coordonnées officielles ne confirment pas l’identité du sommet visible. Annoter sans utiliser une projection du modèle pour choisir les pixels. Exports = brouillons à revoir, jamais validation automatique ≤2°. GNIS : NAD83 ; datum et précision du site caméra non confirmés.</p>
<div class="maps">MAPS</div><p>Fond : USGS The National Map / USGSTopo. Traits : directions géographiques approximatives, pas preuve de visibilité ou d’absence d’occlusion. Le nord est en haut.</p>
<div class="scroll"><table><thead><tr><th>Repère</th><th>Coordonnées NAD83</th><th>Azimut approx.</th><th>Distance approx.</th><th>Pixel annoté</th></tr></thead><tbody id="rows"></tbody></table></div>
<h2>Annotation sur l’image originale</h2><label>Repère <select id="target"></select></label><button id="clear">Effacer ce point</button>
<p>Cliquer le point identifié. Les coordonnées enregistrées restent dans l’image originale 3072 × 2048. Aucune position de sommet prédite n’est superposée.</p>
<div class="photo" id="photo"><img id="cameraImage" alt="Capture originale HPWREN Boucher Hill North" src="PHOTO"><svg id="points" viewBox="0 0 3072 2048"></svg></div>
<label>Relecteur <input id="reviewer" placeholder="Nom du relecteur"></label><button id="download">Exporter les annotations CSV (brouillon)</button>
<div id="status" class="status" aria-live="polite">Aucun pixel annoté. Statut : non revu.</div>
<footer>San Jacinto dépasse 10 km : candidat pour l’azimut seulement, exclu du solveur terrain local. Morgan Hill et Gordon Point sont proches en direction ; confirmer la distinction visuelle et les occultations.<br>Les coordonnées du modèle ne sont pas des références. Voir README.md et les réponses GNIS brutes dans cette même archive.</footer>
<script>const DATA=PAYLOAD;const refs=DATA.references;const selected=document.getElementById('target');const marks={};
refs.forEach((r,i)=>{const o=document.createElement('option');o.value=r.gnis_id;o.textContent=(i+1)+'. '+r.name;selected.appendChild(o)});
function render(){const body=document.getElementById('rows');body.replaceChildren();let svg='';refs.forEach((r,i)=>{const p=marks[r.gnis_id];const tr=document.createElement('tr');const name=document.createElement('td');const a=document.createElement('a');a.href=r.source_url;a.target='_blank';a.rel='noopener';a.textContent=(i+1)+'. '+r.name;name.appendChild(a);tr.appendChild(name);for(const value of [r.latitude.toFixed(6)+', '+r.longitude.toFixed(6),r.approximate_bearing_degrees.toFixed(3)+'°',(r.approximate_distance_m/1000).toFixed(2)+' km',p?p.x+', '+p.y:'Non annoté']){const td=document.createElement('td');td.textContent=value;tr.appendChild(td)}body.appendChild(tr);if(p)svg+='<circle cx="'+p.x+'" cy="'+p.y+'" r="14" fill="none" stroke="#ffeb3b" stroke-width="5"/><text x="'+(p.x+20)+'" y="'+p.y+'" fill="#ffeb3b" font-size="36">'+(i+1)+'</text>'});document.getElementById('points').innerHTML=svg;document.getElementById('status').textContent=Object.keys(marks).length+' point(s) annoté(s). Brouillon non revu ; aucune précision certifiée.'}
document.getElementById('photo').addEventListener('click',e=>{const b=document.getElementById('cameraImage').getBoundingClientRect();const x=Math.min(3071,Math.max(0,Math.round((e.clientX-b.left)/b.width*3072)));const y=Math.min(2047,Math.max(0,Math.round((e.clientY-b.top)/b.height*2048)));marks[selected.value]={x,y};render()});
document.getElementById('clear').onclick=()=>{delete marks[selected.value];render()};
const fields=['reference_id','camera_id','image_timestamp_utc','pixel_x','pixel_y','reference_bearing_degrees','reference_source','coordinate_crs','reference_latitude','reference_longitude','reference_coordinate_uncertainty_m','pixel_uncertainty_px','used_for_pose_fitting','independent_reviewer','review_status','reference_method','reference_bearing_uncertainty_degrees','bearing_frame','calibration_applicability_source'];
const quote=v=>'"'+String(v??'').replaceAll('"','""')+'"';
document.getElementById('download').onclick=()=>{const rows=refs.filter(r=>marks[r.gnis_id]).map(r=>{const p=marks[r.gnis_id];return ['GNIS-'+r.gnis_id,DATA.image.camera_id,DATA.image.capture_timestamp_utc_from_archive_filename,p.x,p.y,r.approximate_bearing_degrees,r.source_url,r.coordinate_crs,r.latitude,r.longitude,'','','unknown',document.getElementById('reviewer').value,'pending_independent_review',r.angular_method,'','unknown','']});if(!rows.length){document.getElementById('status').textContent='Annoter au moins un point avant export.';return}const blob=new Blob(['\\ufeff'+[fields,...rows].map(r=>r.map(quote).join(',')).join('\\r\\n')],{type:'text/csv;charset=utf-8'});const url=URL.createObjectURL(blob);const a=document.createElement('a');a.href=url;a.download='M5_USGS_annotations_DRAFT.csv';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000)};render();</script></html>'''
    html=html.replace('MAPS',''.join(maps)).replace('PHOTO',uri(ROOT/'artifacts/hpwren/boucher_hill_north.jpg')).replace('PAYLOAD',json.dumps(payload))
    (OUT/'comparison.html').write_text(html,encoding='utf-8')
    text='''# Références USGS pour le test M5

Ouvrir `comparison.html` dans un navigateur : cartes USGS, image originale,
trois candidats et annotation des pixels avec export CSV de brouillon.
Tout fonctionne sans connexion après téléchargement de cette archive.

Les noms et coordonnées viennent du service officiel USGS GNIS, couche Landforms,
requête conservée dans gnis_query.json. GNIS fournit NAD83 (EPSG:4269).
La caméra HPWREN n'a pas de datum/incertitude indépendamment confirmé : les
azimuts sont ici de grands cercles approximatifs sur les valeurs publiées.
Ne pas interpréter les décimales comme une précision mesurée.

## Candidats récupérés

'''
    for r in refs:text+=f"- {r['name']} — GNIS {r['gnis_id']} : {r['latitude']:.7f}, {r['longitude']:.7f} ; azimut approx. {r['approximate_bearing_degrees']:.3f}° ; distance {r['approximate_distance_m']/1000:.2f} km. {r['source_url']}\n"
    text+='''
Morgan Hill et Gordon Point sont deux sommets rapprochés en azimut : un sommet
apparent peut masquer un autre. Aucune identité de pic n'est certifiée dans
la photographie par cette application. San Jacinto est hors du solveur 10 km.
Doane Valley (multipoint), Palomar Mountain (ridge) et Boucher Hill (site caméra)
sont conservés dans la réponse source, mais exclus des trois cibles proposées.

## Procédure de test

1. Un relecteur identifie et annote les sommets visibles sans projection modèle.
2. Un second contrôle identité, source, précision des coordonnées et des pixels,
   absence d'emploi dans l'ajustement de pose et validité historique de la calibration.
3. L'export reste `pending_independent_review`, avec `used_for_pose_fitting=unknown`.
   Il ne doit pas être passé directement comme preuve validée au script d'erreur.
4. Après revue des hypothèses géodésiques et des incertitudes, garder les points
   test hors calibration. Le script exige review_status=reviewed_independent,
   used_for_pose_fitting=false, identité caméra/timestamp, relecteur, provenance
   d’applicabilité de calibration et incertitudes. Pour l’azimut, renseigner
   bearing_frame=true_north et la méthode ; les valeurs draft restent bloquées.
   Les métriques restent nominales, sans propagation d’incertitude ni certification.
   Puis utiliser evaluate_hpwren_bearings.py. Archiver les
   pixels choisis avant de lire les erreurs ; ne pas déplacer les annotations
   pour améliorer le score. Le script actuel ne certifie pas l'indépendance.

Accepted reference count = 0 ; field_validated = false. Les données officielles
ferment la recherche de coordonnées de ces candidats, pas la validation des appariements.
Les cartes ne garantissent pas la visibilité, ni l'absence d'occlusion.

Sources de méthode : https://www.usgs.gov/us-board-on-geographic-names/what-geographic-names-information-system-gnis
et https://carto.nationalmap.gov/arcgis/rest/services/geonames/MapServer/5 .
GNIS situe les sommets au point haut, mais les vallées à leur embouchure :
ne pas confondre le nom d'une vallée et un pixel précis au centre du paysage.
'''
    (OUT/'README.md').write_text(text,encoding='utf-8')
    print(json.dumps({'references':len(refs),'excluded':len(excluded),'page':str(OUT/'comparison.html')}))

if __name__=='__main__':main()
