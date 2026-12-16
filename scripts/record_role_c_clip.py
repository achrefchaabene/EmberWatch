"""Record only the explicitly selected demo browser window with bundled FFmpeg."""
import argparse,json,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/demo_20261215'

def main():
    p=argparse.ArgumentParser();p.add_argument('--window-title',required=True)
    p.add_argument('--chapter',type=int,required=True);p.add_argument('--seconds',type=float,default=15)
    p.add_argument('--window-id',type=int)
    a=p.parse_args()
    if not a.window_title.startswith('EmberWatch Role C Demo'):raise ValueError('Only the dedicated demo window may be captured')
    if not 0<=a.chapter<=8 or not 1<=a.seconds<=45:raise ValueError('Bounded chapter/time required')
    local=list((OUT/'tools').glob('ffmpeg*.exe'))
    ff=local[0] if local else next((Path(sys.prefix)/'Lib/site-packages/imageio_ffmpeg/binaries').glob('ffmpeg*.exe'))
    target=OUT/f'raw-{a.chapter:02}.mp4'
    capture='hwnd='+str(a.window_id) if a.window_id else 'title='+a.window_title
    command=[str(ff),'-y','-f','gdigrab','-framerate','12','-draw_mouse','1','-i',capture,
        '-t',str(a.seconds),'-vf','scale=1280:720:force_original_aspect_ratio=decrease,pad=1280:720:(ow-iw)/2:(oh-ih)/2',
        '-c:v','libx264','-preset','ultrafast','-crf','22','-pix_fmt','yuv420p','-an',str(target)]
    with (OUT/f'capture-{a.chapter:02}.log').open('w',encoding='utf-8') as log:
        r=subprocess.run(command,stdout=log,stderr=log)
    if r.returncode:raise RuntimeError((OUT/f'capture-{a.chapter:02}.log').read_text(encoding='utf-8')[-2000:])
    print(json.dumps({'chapter':a.chapter,'video':str(target),'bytes':target.stat().st_size,
                      'capture':'Native dedicated-window screen recording; no desktop/audio capture'}))

if __name__=='__main__':main()
