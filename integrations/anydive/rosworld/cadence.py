import argparse
import json
import socket
from statistics import median
from threading import Thread
from time import monotonic, sleep
from urllib.request import Request, urlopen
import numpy as np
from PIL import Image
from io import BytesIO
import yaml
from pathlib import Path

PATTERN = '''import tkinter as tk, time, socket
r = tk.Tk()
r.overrideredirect(True)
left,top=(r.winfo_screenwidth()-960)//2,(r.winfo_screenheight()-540)//2
r.geometry(f'960x540+{left}+{top}')
c = tk.Canvas(r,highlightthickness=0)
c.pack(fill='both',expand=True)
bits = [c.create_rectangle(120*i,0,120*(i+1),540,outline='') for i in range(8)]
original = r.winfo_pointerxy()
listener = socket.socket()
listener.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
listener.bind(('0.0.0.0',8006))
listener.listen(1)
listener.settimeout(10)
conn,_ = listener.accept()
conn.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
start = time.monotonic()
def draw(event):
    n = (event.x-90)//3
    if not 0<=n<256: return
    for i,b in enumerate(bits): c.itemconfigure(b,fill='white' if (n>>i)&1 else 'black')
    try: conn.sendall(bytes([n]))
    except OSError: finish()
def finish():
    c.unbind('<Motion>')
    c.event_generate('<Motion>',warp=True,x=original[0]-left,y=original[1]-top)
    r.after(100,r.destroy)
def step():
    elapsed=time.monotonic()-start
    if elapsed>DURATION: return finish()
    n=int(elapsed*10)%256
    c.event_generate('<Motion>',warp=True,x=90+3*n,y=60)
    r.after(100,step)
c.bind('<Motion>',draw)
r.after(250,step)
r.mainloop()
'''


def panel(jpeg, settings):
    width, height = settings['desktop_px']
    with Image.open(BytesIO(jpeg)) as eye:
        points = np.array(settings['panel_corners']) * (np.array(eye.size) / 2) / settings['calibration_px']
        matrix = []
        for (x, y), (u, v) in zip([(0,0), (width,0), (width,height), (0,height)], points):
            matrix.extend([[x,y,1,0,0,0,-u*x,-u*y], [0,0,0,x,y,1,-v*x,-v*y]])
        coeff = np.linalg.solve(matrix, points.flatten())
        image = eye.transform((width, height), Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BICUBIC)
        buf = BytesIO()
        image.save(buf, 'JPEG', quality=92)
        return buf.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('vm_state', type=Path)
    parser.add_argument('demo_port', type=int)
    parser.add_argument('--seconds', type=int, default=15)
    args = parser.parse_args()
    if not 3 <= args.seconds <= 16:
        parser.error('Use 3–16 seconds to avoid wrapping the 8-bit reference')
    ports = json.loads(args.vm_state.read_text())['ports']
    config = yaml.safe_load(Path(__file__).with_name('rosworld.yaml').read_text())
    settings = config['benchmark']
    hz = config['observation']['sample_hz']
    jitter = config['observation']['jitter_ms']/1000
    base = f'http://127.0.0.1:{args.demo_port}'

    def state():
        return json.load(urlopen(base+'/state', timeout=3))

    if state()['goal']:
        raise RuntimeError('Demo is busy')
    pattern = PATTERN.replace('DURATION',str(args.seconds+8))
    launch = f'import subprocess as s; s.Popen(["python","-c",{pattern!r}],stdin=s.DEVNULL,stdout=s.DEVNULL,stderr=s.DEVNULL,start_new_session=True)'
    req = Request(f"http://127.0.0.1:{ports['5000']}/execute", json.dumps({'command':['python','-c',launch]}).encode(),{'Content-Type':'application/json'})
    if json.load(urlopen(req, timeout=15))['returncode']:
        raise RuntimeError('Guest benchmark launch failed')
    sent = {}

    def reference():
        deadline = monotonic()+12
        while monotonic()<deadline:
            try:
                with socket.create_connection(('127.0.0.1',ports['8006']),timeout=3) as sock:
                    while data := sock.recv(1):
                        sent.setdefault(data[0],monotonic())
                    if sent: return
            except OSError:
                pass
            sleep(.1)

    def marker():
        data = urlopen(base+'/eye',timeout=3).read()
        when = monotonic()
        with Image.open(BytesIO(panel(data,settings))) as im:
            value = sum((im.getpixel((im.width//2-420+120*i,im.height//2))[0]>130)<<i for i in range(8))
        return value,when

    Thread(target=reference,daemon=True).start()
    deadline = monotonic()+10
    while monotonic()<deadline:
        before = state()['frame_seq']
        prev,observed = marker()
        if state()['frame_seq'] != before: continue
        if prev in sent and len(sent)>12: break
        sleep(.05)
    else:
        raise RuntimeError('No matching Eye pattern and motion reference')
    while monotonic() < deadline + 3:
        a = state()
        if a['frame_seq'] != before:
            prev,observed = marker()
            break
        sleep(.01)
    else:
        raise RuntimeError('Eye stalled during warmup')
    seq = a['frame_seq']
    start = observed
    first = len(sent)
    delays = []
    last_seen = when = start
    gaps = []
    b = a
    expected = round(args.seconds * hz)
    while seq - a['frame_seq'] < expected and monotonic()-start < args.seconds + 2:
        sleep(.015)
        b = state()
        if b['frame_seq']==seq: continue
        seq = b['frame_seq']
        n,when = marker()
        if n!=prev and n in sent:
            gaps.append(when-last_seen)
            last_seen = when
            delays.append(round(1000*(when-sent[n])))
        prev = n
    elapsed = when-start
    if not delays:
        raise RuntimeError('No visible changes on Eye')
    gaps.append(when-last_seen)
    print({k:round((b[k]-a[k])/elapsed,2) for k in ('frame_seq','desktop_samples','desktop_changes')},
          'pointer Hz',round((len(sent)-first)/elapsed,2),'visible Hz',round(len(delays)/elapsed,2),
          'reference-to-Eye ms median/p95',median(delays),sorted(delays)[int(.95*len(delays))],
          'max gap ms',round(max(gaps)*1000))
    counts = [b[k]-a[k] for k in ('frame_seq','desktop_samples','desktop_changes')]
    if (counts != [expected]*3 or len(delays) != expected or
            any(abs(gap - 1/hz) > jitter for gap in gaps[:-1]) or max(delays) > 1000/hz):
        raise SystemExit(f'Sync missed: {hz} Hz, counts={counts}, visible={len(delays)}')
    print(f'Sync passed: {hz} Hz, counts={counts}, visible={len(delays)}')


if __name__=='__main__':
    main()
