import json
import secrets
import socket
from time import monotonic, sleep


SERVER = '''
import sys, socket, json, secrets, time, errno
sys.path.insert(0, '/tmp')
import ctypes.util, functools
ctypes.util.find_library = functools.lru_cache(maxsize=8)(ctypes.util.find_library)
from peripheralsim_mouse_input import dispatch
dispatch([])
with socket.socket() as listener:
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    deadline = time.monotonic() + 15
    while True:
        try:
            listener.bind(('0.0.0.0',8080))
            break
        except OSError as exc:
            if exc.errno != errno.EADDRINUSE or time.monotonic() >= deadline:
                raise
            time.sleep(.25)
    listener.listen(1)
    listener.settimeout(30)
    while True:
        conn, _ = listener.accept()
        with conn, conn.makefile('rb') as stream:
            conn.settimeout(3)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if not secrets.compare_digest(stream.readline(128).strip(), token.encode()):
                continue
            conn.settimeout(None)
            conn.sendall(b'OK\\n')
            for line in stream:
                events = json.loads(line)
                if events:
                    if any(e['kind'] not in ('button','move','scroll') for e in events):
                        raise ValueError('unexpected event')
                    dispatch(events)
                conn.sendall(b'OK\\n')
            break
'''


def connect(bridge, port):
    token = secrets.token_hex(24)
    script = f'token={token!r}\n' + SERVER
    bridge.execute(f'import subprocess as s; s.Popen(["python","-c",{script!r}],stdin=s.DEVNULL,stdout=s.DEVNULL,stderr=s.DEVNULL,start_new_session=True)')
    deadline = monotonic()+20
    while True:
        sock = socket.socket()
        sock.settimeout(4)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        try:
            sock.connect(('127.0.0.1',port))
            sock.sendall(token.encode()+b'\n')
            stream = sock.makefile('rb')
            if stream.readline(16) != b'OK\n':
                raise ConnectionError('guest input channel unavailable')
            break
        except OSError:
            sock.close()
            if monotonic()>deadline:
                raise
            sleep(.2)

    def dispatch(events):
        sock.sendall(json.dumps(events).encode()+b'\n')
        if stream.readline(16) != b'OK\n':
            raise RuntimeError('missing guest mouse acknowledgement')

    bridge._dispatch_mouse = dispatch
