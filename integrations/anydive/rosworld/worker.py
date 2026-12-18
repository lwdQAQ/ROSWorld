import json
import socket
import sys
from pathlib import Path
from deployment import configure, read_config
from policy import LiveDemo


def main(fd, port, config):
    settings = read_config(Path(config))
    if settings['execution']['embodiment'] == 'dual_franka_inspire':
        configure(settings, Path(config).parent)
        sys.path.insert(0, str(settings['paths']['rosworld_root'] / 'PeripheralSim'))
    with socket.socket(fileno=int(fd)) as sock, sock.makefile('rb') as frames, LiveDemo(settings, int(port)) as demo:
        for line in frames:
            meta = json.loads(line)
            jpeg = frames.read(meta.pop('size'))
            with demo.lock:
                was_resetting = bool(demo.pending and demo.pending[1] == 'reset')
            if jpeg:
                action = demo.update(jpeg, **meta)
            else:
                with demo.lock:
                    action = demo.poll_result()
            with demo.lock:
                if action and demo.pending[0] != demo.rev:
                    action = demo.pending = None
                if action and action[0] != demo.command:
                    raise ValueError('Action does not match the configured robot')
                reset = bool(not was_resetting and demo.pending and demo.pending[1] == 'reset')
                reply = dict(rev=-1 if demo.preempt else demo.rev, action=action, reset=reset,
                             poll=bool(demo.goal) and demo.rev in demo.jobs)
            sock.sendall(json.dumps(reply).encode()+b'\n')


if __name__ == '__main__':
    main(*sys.argv[1:])
