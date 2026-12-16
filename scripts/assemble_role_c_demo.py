"""Assemble genuine UI captures with disclosed synthetic narration; no simulated UI."""
import json, re, subprocess, hashlib
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont, ImageStat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'artifacts/demo_20261215'
FF = OUT / 'tools/ffmpeg-win-x86_64-v7.1.exe'
FINAL = OUT / 'EmberWatch_Demo_Role_C_AR_20261215.mp4'
SHOTS = [['01-role.png'], ['02-map.png','02-map-filter.png','02-map.png'],
         ['03-m5-input.png','03-m5-result.png'], ['04-benchmark.png'],
         ['05-explanations.png'], ['06-tunisia.png'], ['07-usgs.png'], ['08-tests.png']]

def run(args):
    p = subprocess.run([str(FF), '-hide_banner', *map(str,args)], capture_output=True, text=True)
    if p.returncode: raise RuntimeError(p.stderr[-4000:])
    return p.stderr

def duration(path):
    p = subprocess.run([str(FF),'-i',str(path)],capture_output=True,text=True)
    m = re.search(r'Duration: (\d+):(\d+):(\d+\.\d+)',p.stderr)
    if not m: raise ValueError(p.stderr[-1000:])
    h,mn,s=map(float,m.groups()); return 3600*h+60*mn+s

def stamp(t):
    ms=round(t*1000); h,ms=divmod(ms,3600000); m,ms=divmod(ms,60000); s,ms=divmod(ms,1000)
    return f'{h:02}:{m:02}:{s:02},{ms:03}'

def main():
    chapters=json.loads((OUT/'chapters.json').read_text(encoding='utf-8'))
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',16)
    timeline=[]; clock=0; subtitles=[]; count=0
    for i,(chapter,shots) in enumerate(zip(chapters,SHOTS),1):
        voice=OUT/f'voice-{i:02}.mp3'; seconds=duration(voice)+0.4
        records=[]
        for j,name in enumerate(shots):
            source=OUT/'frames'/name
            im=Image.open(source).convert('RGB').resize((1280,720))
            assert max(ImageStat.Stat(im).stddev)>10, 'Blank capture'
            draw=ImageDraw.Draw(im); draw.rectangle((0,692,1280,720),fill='#071a1d')
            draw.text((15,698),'Captures reelles montees / pauses sur image | Voix synthetique ar-TN | 15-12-2026',font=font,fill='#f0d77a')
            target=OUT/'frames'/f'video-{i:02}-{j:02}.png'; im.save(target)
            records.append((target,seconds/len(shots)))
        listing=OUT/f'stills-{i:02}.txt'
        listing.write_text(''.join(f"file '{p.as_posix()}'\nduration {d:.6f}\n" for p,d in records)+f"file '{records[-1][0].as_posix()}'\n",encoding='utf-8')
        segment=OUT/f'chapter-{i:02}.mp4'
        run(['-y','-f','concat','-safe','0','-i',listing,'-i',voice,'-t',f'{seconds:.3f}',
             '-vf','fps=24,format=yuv420p','-c:v','libx264','-preset','veryfast','-crf','21',
             '-c:a','aac','-b:a','128k','-af','apad','-movflags','+faststart',segment])
        actual=duration(segment)
        timeline.append({**chapter,'start_seconds':clock,'duration_seconds':actual,'captures':shots,
                         'voice':'ar-TN-ReemNeural (synthetic)','sha256_audio':hashlib.sha256(voice.read_bytes()).hexdigest()})
        phrases=[s.strip() for s in chapter['narration'].split('.') if s.strip()]
        weights=[len(s) for s in phrases]; total=sum(weights); cursor=clock
        for phrase,w in zip(phrases,weights):
            end=cursor+actual*w/total; count+=1
            subtitles.append(f'{count}\n{stamp(cursor)} --> {stamp(end)}\n{phrase}.\n'); cursor=end
        clock+=actual
        print(f'Encoded chapter {i}/8 ({actual:.1f}s)',flush=True)
    (OUT/'concat.txt').write_text(''.join(f"file 'chapter-{i:02}.mp4'\n" for i in range(1,9)),encoding='utf-8')
    run(['-y','-f','concat','-safe','0','-i',OUT/'concat.txt','-c','copy','-movflags','+faststart',FINAL])
    (OUT/'EmberWatch_Demo_Role_C_AR_20261215.srt').write_text('\n'.join(subtitles),encoding='utf-8-sig')
    (OUT/'video_chapters.json').write_text(json.dumps(timeline,ensure_ascii=False,indent=2),encoding='utf-8')
    decode=run(['-v','error','-i',FINAL,'-f','null','-'])
    volume=run(['-i',FINAL,'-vn','-af','volumedetect','-f','null','-'])
    mean=float(re.search(r'mean_volume: ([\-\d.]+)',volume).group(1)); assert mean>-60
    verification={'file':FINAL.name,'duration_seconds':duration(FINAL),'chapters':8,'resolution':[1280,720],
                  'format':'H.264/AAC','mean_volume_db':mean,'decode_errors':decode.strip(),
                  'capture_method':'CUA genuine application still captures, edited holds and cuts; not a continuous screen recording',
                  'narration':'synthetic Tunisian Arabic, not user voice','sha256':hashlib.sha256(FINAL.read_bytes()).hexdigest()}
    (OUT/'video_verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    (OUT/'README_VIDEO.md').write_text('# Demo Role C — 15 décembre 2026\n\nVidéo commentée en arabe tunisien, voix synthétique. Captures réelles de l’application assemblées avec coupes et pauses sur image : il ne s’agit pas d’une capture continue.\n\nLe filtre de carte et le calcul M5 ont été actionnés dans l’interface. Le JSON M5 est une fixture synthétique ; la précision terrain reste non validée. Les graphiques montrent les résultats conservés, sans nouvel entraînement.\n\nLe fichier SRT contient le texte arabe ; video_chapters.json fournit les chapitres et leur minutage. video_verification.json consigne le contrôle de décodage et du niveau audio.\n',encoding='utf-8')
    print(json.dumps(verification),flush=True)

if __name__=='__main__': main()
