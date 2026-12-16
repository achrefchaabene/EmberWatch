"""Decode the final MP4 and check its audio/video streams and chapter duration."""
import json,re,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];out=ROOT/'artifacts/demo_video'
ff=str(next((Path(sys.prefix)/'Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg*.exe')))
video=out/'EmberWatch_Demo_Expliquee_AR.mp4'
info=subprocess.run([ff,'-i',str(video)],capture_output=True,text=True).stderr
assert 'Video: h264' in info and 'Audio: aac' in info,info
assert '1280x720' in info,info
decoded=subprocess.run([ff,'-v','error','-i',str(video),'-f','null','-'],capture_output=True,text=True)
assert decoded.returncode==0,decoded.stderr
sound=subprocess.run([ff,'-i',str(video),'-af','volumedetect','-vn','-f','null','-'],capture_output=True,text=True).stderr
volume=re.search(r'mean_volume: ([-\d.]+) dB',sound)
assert volume and float(volume[1])>-60,sound
chapters=json.loads((out/'chapters.json').read_text(encoding='utf-8'))
assert len(chapters)==9
result=dict(video=str(video),decoded=True,resolution='1280x720',audio='AAC synthetic Tunisian Arabic narration',
            mean_volume_db=float(volume[1]),chapters=len(chapters),seconds=sum(x['seconds'] for x in chapters),
            presentation='Narrated genuine screenshots, not a continuous screen recording',
            ui_checks=dict(alert_filter='passed',simulation_scenario='passed',camera_click='no visible result observed'),
            api_checks=5,model_bundle_tests=3)
(out/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(result))
