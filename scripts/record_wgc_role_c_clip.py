"""GPU-aware recording of one CUA-selected window, with no UI input or desktop capture."""
import argparse,json,subprocess,sys,threading,time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'artifacts/demo_20261215'
sys.path.insert(0,str(OUT/'tools/capture_lib'))
import cv2
import numpy as np
from windows_capture import WindowsCapture

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--window-id',type=int,required=True)
    parser.add_argument('--chapter',type=int,required=True);parser.add_argument('--seconds',type=float,default=16)
    args=parser.parse_args()
    if args.window_id!=9505014:raise ValueError('Only the explicitly CUA-selected demo window is authorized for this recording')
    if not 0<=args.chapter<=8 or not 1<=args.seconds<=45:raise ValueError('Bounded chapter/time required')
    ff=next((OUT/'tools').glob('ffmpeg*.exe'));target=OUT/f'raw-{args.chapter:02}.mp4'
    state={'frame':None,'arrived':0,'closed':False};lock=threading.Lock()
    capture=WindowsCapture(window_hwnd=args.window_id,cursor_capture=True,draw_border=True,
                           minimum_update_interval=80)
    @capture.event
    def on_frame_arrived(frame,capture_control):
        image=cv2.resize(frame.frame_buffer,(1280,720),interpolation=cv2.INTER_AREA)
        with lock:state.update(frame=np.ascontiguousarray(image).copy(),arrived=state['arrived']+1)
    @capture.event
    def on_closed():state['closed']=True
    control=capture.start_free_threaded();deadline=time.monotonic()+12
    try:
        while state['frame'] is None and time.monotonic()<deadline:time.sleep(.05)
        if state['frame'] is None:raise RuntimeError('No window graphics frame received')
        if float(state['frame'][:,:,:3].std())<3:raise RuntimeError('Capture frame is black/unusable')
        command=[str(ff),'-y','-f','rawvideo','-pixel_format','bgra','-video_size','1280x720',
            '-framerate','12','-i','pipe:0','-an','-c:v','libx264','-preset','ultrafast','-crf','22',
            '-pix_fmt','yuv420p',str(target)]
        with (OUT/f'capture-{args.chapter:02}.log').open('w',encoding='utf-8') as log:
            proc=subprocess.Popen(command,stdin=subprocess.PIPE,stdout=log,stderr=log)
            count=round(args.seconds*12);started=time.monotonic()
            print(f'Window recording chapter {args.chapter} started',flush=True)
            try:
                for index in range(count):
                    if state['closed']:raise RuntimeError('Selected window closed during recording')
                    with lock:image=state['frame']
                    proc.stdin.write(image.tobytes())
                    delay=started+(index+1)/12-time.monotonic()
                    if delay>0:time.sleep(delay)
            finally:proc.stdin.close();proc.wait(timeout=20)
            if proc.returncode:raise RuntimeError('Window clip encoding failed')
        evidence={'chapter':args.chapter,'seconds':args.seconds,'frames_encoded':count,
            'source_frames_arrived':state['arrived'],'method':'Windows Graphics Capture, exact CUA-selected HWND only',
            'window_id':args.window_id,'audio_captured':False,'desktop_captured':False,'bytes':target.stat().st_size}
        (OUT/f'capture-{args.chapter:02}.json').write_text(json.dumps(evidence,indent=2))
        print(json.dumps(evidence),flush=True)
    finally:control.stop()

if __name__=='__main__':main()
