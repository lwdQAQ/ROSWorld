from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
import os
from pathlib import Path
import socket
from threading import Thread
from time import monotonic, sleep
from types import SimpleNamespace
from urllib.request import Request, urlopen

from PIL import Image
import yaml
from simulator import LiveDemo
from x5_spec import ROBODOJO_ZERO_ACTION as ZERO


class Model(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        data = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        self.server.requests.append(data)
        sleep(.05)
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.end_headers()
        event = {'type': 'response.output_text.delta', 'delta': '```json\n'+json.dumps(ZERO)+'\n```'}
        try:
            self.wfile.write(b'data: '+json.dumps(event).encode()+b'\n\n')
        except BrokenPipeError:
            return


def main():
    with ThreadingHTTPServer(('127.0.0.1', 0), Model) as model:
        model.requests = []
        Thread(target=model.serve_forever, daemon=True).start()
        os.environ.update(OPENAI_API_KEY='sk-'+'x'*32,
                          OPENAI_BASE_URL=f'http://127.0.0.1:{model.server_port}/v1')
        os.environ.pop('OPENAI_TUNNEL_PORT', None)
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        origin = f'http://127.0.0.1:{port}'
        path = Path(__file__).with_name('dual.yaml')
        cfg = yaml.safe_load(path.read_text())
        cfg['config_path'] = path
        buffer = BytesIO()
        Image.new('RGB', (480, 320)).save(buffer, 'JPEG')
        frame = buffer.getvalue()
        sent = []

        def execute(args, current):
            assert current() and args == ZERO
            sent.append(monotonic())
            yield
            return 'reached'

        env = SimpleNamespace(dual=SimpleNamespace(motion=SimpleNamespace(state=lambda: ZERO), execute=execute))

        def instruct(text):
            req = Request(origin+'/instruction', json.dumps({'text': text}).encode(),
                          {'Content-Type': 'application/json', 'Origin': origin})
            assert urlopen(req, timeout=2).read() == b'OK'

        def status():
            return json.load(urlopen(origin+'/state', timeout=2))

        with LiveDemo(cfg, port) as demo:
            demo.update(frame, env)
            instruct('synthetic clock')
            latencies = []
            for n in range(1, 9):
                start = monotonic()
                demo.update(frame, env)
                while len(sent) < n and monotonic()-start < .4:
                    demo.service_motion(env)
                    sleep(.004)
                assert len(sent) == n, status()['status']
                demo.service_motion(env)
                assert demo.receipt['result'] == 'reached'
                live = status()
                assert live['frame_seq'] == n+1
                latencies.append(live['latency_ms']['dispatch'])
            turns = model.requests[-1]['input']
            counts = [sum(b['type']=='input_image' for b in t['content']) for t in turns[::2]]
            assert len(turns) == 15 and counts == [0,0,0,2,2,2,2,2], counts
            assert all('omitted' in t['content'][-1]['text'] for t in turns[:6:2])
            demo.update(frame, env)
            instruct('')
            sleep(.09)
            demo.service_motion(env)
            assert len(sent) == 8 and not status()['goal']
            print('image counts', counts, 'dispatch ms', latencies)
        model.shutdown()


if __name__ == '__main__':
    main()
