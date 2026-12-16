"""Build a narrated walkthrough from genuine CUA screenshots and measured checks."""
import asyncio,json,subprocess,textwrap,wave
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import sys
import edge_tts

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/demo_video'
SCENES=[
('Ton role C','01-map.png','Ton travail : prevision M6 + geometrie M5.',
 'مرحبا. في الفيديو هذا نفسروا خدمة إمبرواتش. دورك فيه جزئين: توقّع النشاط الناري لليوم الموالي، وحساب الاتجاه والموقع انطلاقا من صورة كاميرا. الصور المعروضة مأخوذة من التطبيق الحقيقي أثناء الاختبار.'),
('1. Carte Tunisie','02-filter.png','Rejeu du 16 aout 2025. Pas une alerte en direct.',
 'هاذي خريطة تونس. التطبيق يعرض إعادة تشغيل تاريخية ليوم ستة عشر أوت ألفين وخمسة وعشرين. اللون يمثّل احتمال رصد نشاط ناري غدوة. الخريطة تستعمل موديل تونس، بثلاثة أيام وعشرين متغيّر. موش نفس موديل التجارب العمومية.'),
('2. Test du filtre','02-filter.png','Clic reel : le bouton change. 4 cellules au-dessus du seuil.',
 'جرّبنا زر إظهار الخلايا فوق العتبة. الزر تبدّل إلى إظهار كل الخلايا، وبقات أربع خلايا فوق العتبة المختارة على بيانات التحقق. هذا يثبت تفاعل الواجهة، أمّا ما يثبتش وحده صحة توقّع النار في الواقع.'),
('3. Simulation ideale','03-m5-ideal.png','23 cibles / 23 intersections. Erreur ideale proche de zero.',
 'في جزء الكاميرا، نبدأوا بمحاكاة عندها أهداف مواقعها معروفة. في الحالة المثالية، رجعنا ثلاثة وعشرين هدف من ثلاثة وعشرين، بخطأ قريب من الصفر. هذا اختبار لصحة الحسابات الهندسية في عالم افتراضي.'),
('4. Ajouter des erreurs','04-m5-noise.png','Bruit combine : erreur moyenne 58,59 m ; P95 176,91 m.',
 'بعد بدّلنا السيناريو وزدنا أخطاء في البكسل والاتجاه وارتفاع الكاميرا. متوسط خطأ الموقع ولى قرابة تسعة وخمسين متر، وخمسة وتسعين بالمائة من الأخطاء أقل من مائة وسبعة وسبعين متر. الأرقام هاذي تخص المحاكاة فقط. دقة الواقع مازالت غير مثبتة.'),
('5. Camera reelle HPWREN','05-camera.png','Image reelle disponible. Precision terrain non validee.',
 'هاذي صورة حقيقية من كاميرا إتش بي دبليو آر إن. وجود صورة حقيقية ما يعنيش أن تحديد موقع الحريق صحيح. يلزم معالم مستقلة بإحداثيات معروفة، ومعايرة مناسبة وارتفاع موثوق. أثناء التصوير، النقرة على الصورة ما أظهرتش نتيجة جديدة؛ لذلك ما نعلنوش نجاح التفاعل هذا.'),
('6. Resultats du benchmark','../wfts_final/test_comparison.png','WFTS : ConvLSTM 5 jours BCE. AP 0,5818 ; F1 0,5783.',
 'في التوقع، كمّلنا عشر تجارب تحقق، وأربع مقارنات على الاختبار. اختارت بيانات التحقق موديل كونف إل إس تي إم، بخمسة أيام وخسارة بي سي إي. في الاختبار، إي بي قرابة صفر فاصلة ثمانية وخمسين، وإف واحد قرابة صفر فاصلة ثمانية وخمسين. هاذم مقاييس، موش نسبة صحة. التحسن على يو نات صغير، وعنا تقسيمة واحدة وبذرة واحدة.'),
('7. Comment verifier ?','../wfts_final/test_reliability.png','Donnees separees + comparaison aux labels + baselines + calibration.',
 'اختبرنا خمسة مسارات في واجهة البرمجة المحلية، والكل رجع استجابة ناجحة. وزادة نجحوا ثلاثة اختبارات لتحميل الأوزان وصحة المدخلات والنتائج. باش تثبت الفائدة العلمية، قارن التوقع بالمرجع وبطرق بسيطة، وراجع الإنذارات الغالطة والنار اللي فاتت الموديل، ومعايرة الاحتمالات. نجاح الكود وحده ما يكفيش.'),
('8. Ce qui reste','04-m5-noise.png','Integration Role B ; erreurs WFTS ; cas Tunisie ; validation M5.',
 'الباقي هو تحليل أخطاء وتفسير الموديل النهائي، حالات تونس بأدلة مستقلة، وتقييم الكاميرا على معالم حقيقية. حزمة التسليم لغفران جاهزة فيها الأوزان والمعايرة ومثال تشغيل. ما يلزمش تعاود تدريب نفس التجارب. الفيديو هذا شرح بصوت اصطناعي مع لقطات حقيقية، موش تسجيل شاشة متواصل.'),
]

def lines(draw,text,font,width):
    result=[];current=''
    for word in text.split():
        candidate=(current+' '+word).strip()
        if draw.textlength(candidate,font=font)>width and current:result.append(current);current=word
        else:current=candidate
    if current:result.append(current)
    return result

async def main():
    OUT.mkdir(exist_ok=True,parents=True)
    ff=str(next((Path(sys.prefix)/'Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')))
    font=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',27)
    title=ImageFont.truetype('C:/Windows/Fonts/arialbd.ttf',36)
    small=ImageFont.truetype('C:/Windows/Fonts/arial.ttf',19)
    clips=[];manifest=[]
    for i,(heading,screenshot,caption,speech) in enumerate(SCENES,1):
        audio=OUT/f'voice-{i:02}.mp3'
        if not audio.exists():
            await edge_tts.Communicate(speech,'ar-TN-ReemNeural',rate='-5%').save(str(audio))
        probe=subprocess.run([ff,'-i',str(audio)],capture_output=True,text=True)
        import re
        match=re.search(r'Duration: (\d+):(\d+):([\d.]+)',probe.stderr)
        if not match:raise RuntimeError(probe.stderr)
        duration=int(match[1])*3600+int(match[2])*60+float(match[3])+1
        frame=Image.new('RGB',(1280,720),'#0b191b');d=ImageDraw.Draw(frame)
        d.text((35,25),'EmberWatch | Demo expliquee',font=small,fill='#f1c65b')
        d.text((35,65),heading,font=title,fill='white')
        shot=Image.open(OUT/screenshot).convert('RGB')
        # Detail crops keep real controls and maps readable in a landscape video.
        crops={1:(0,0,487,490),2:(0,470,487,990),3:(0,300,487,800),
               4:(0,300,487,800),5:(0,950,487,1450),6:(0,490,487,1010),
               9:(0,950,487,1450)}
        if i in crops:shot=shot.crop(crops[i])
        shot.thumbnail((720,500))
        frame.paste(shot,(35+(720-shot.width)//2,145+(500-shot.height)//2))
        y=180
        for line in lines(d,caption,font,435):d.text((800,y),line,font=font,fill='#f1c65b');y+=39
        y+=35
        for line in lines(d,'Captures reelles de l application. Explication en arabe tunisien, voix synthetique. Les limites sont indiquees dans chaque etape.',small,435):d.text((800,y),line,font=small,fill='#ccdad7');y+=28
        d.text((35,680),f'{i:02} / {len(SCENES):02}    |    Recherche et prototype — aucune alerte operationnelle',font=small,fill='#a9c2be')
        png=OUT/f'scene-{i:02}.png';frame.save(png)
        clip=OUT/f'clip-{i:02}.mp4'
        subprocess.run([ff,'-y','-loop','1','-i',str(png),'-i',str(audio),'-t',str(duration),'-r','24','-c:v','libx264','-preset','fast','-tune','stillimage','-pix_fmt','yuv420p','-c:a','aac','-af','apad','-shortest',str(clip)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        clips.append(clip);manifest.append(dict(chapter=i,title=heading,seconds=duration,source=screenshot,caption=caption,narration=speech))
        print(f'Chapter {i}/{len(SCENES)} complete',flush=True)
    concat=OUT/'concat.txt';concat.write_text('\n'.join("file '"+p.as_posix()+"'" for p in clips),encoding='utf-8')
    target=OUT/'EmberWatch_Demo_Expliquee_AR.mp4'
    subprocess.run([ff,'-y','-f','concat','-safe','0','-i',str(concat),'-c','copy','-movflags','+faststart',str(target)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
    (OUT/'chapters.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    def stamp(seconds):
        ms=round(seconds*1000);return f'{ms//3600000:02}:{ms//60000%60:02}:{ms//1000%60:02},{ms%1000:03}'
    now=0;subtitles=[]
    for chapter in manifest:
        subtitles.append(f"{chapter['chapter']}\n{stamp(now)} --> {stamp(now+chapter['seconds'])}\n{chapter['narration']}\n")
        now+=chapter['seconds']
    (OUT/'EmberWatch_Demo_AR.srt').write_text('\n'.join(subtitles),encoding='utf-8')
    print(json.dumps(dict(video=str(target),seconds=sum(x['seconds'] for x in manifest),bytes=target.stat().st_size)),flush=True)

if __name__=='__main__':asyncio.run(main())
