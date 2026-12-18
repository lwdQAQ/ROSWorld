import json
import math
import os
import signal
import socket
import subprocess
import sys
from pathlib import Path
from time import monotonic


class LiveDemo:
    def __init__(self, config, port):
        self.config, self.port = config, port
        self.worker = self.motion = None
        self.restart = True
        self.retry = 0
        self.polling = False
        self.next_poll = 0
        self.poll_interval = config.get('streaming', {}).get('dispatch_poll_ms', 15) / 1000
        self.receipt = None
        self.phase = None
        self.version = None

    def __enter__(self):
        self.old = signal.signal(signal.SIGHUP, self.reload)
        return self

    def reload(self, *_):
        self.restart = True

    def stop(self):
        if self.worker:
            self.sock.close()
            if self.worker.poll() is None:
                self.worker.terminate()
                try:
                    self.worker.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    self.worker.kill()
                    self.worker.wait()
            self.worker = None

    def __exit__(self, *_):
        signal.signal(signal.SIGHUP, self.old)
        self.stop()

    def launch(self):
        import importlib, pointing
        importlib.reload(pointing)
        self.stop()
        self.restart = False
        self.polling = False
        self.version = self.receipt = None
        self.sock, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(12)
        with child:
            script = Path(__file__).with_name('worker.py')
            config = self.config.get('config_path', script.with_name('rosworld.yaml'))
            self.worker = subprocess.Popen(
                [sys.executable, '-B', '-u', str(script), str(child.fileno()), str(self.port), str(config)],
                pass_fds=(child.fileno(),), stdin=subprocess.DEVNULL)
        print('CONTROL worker', self.worker.pid, 'sim', os.getpid(), flush=True)

    def update(self, jpeg, env, **counts):
        if self.restart and monotonic() >= self.retry:
            self.launch()
        if not self.worker:
            if self.motion is not None:
                self.advance(env, {})
            return
        try:
            if hasattr(env, 'dual'):
                counts['arm_state'] = env.dual.motion.state()
            elif hasattr(env, 'execute_hand'):
                counts['arm_state'] = env.proprioception()
            else:
                counts['arm_state'] = env.control.tip_pose()[0].tolist()
            header = json.dumps(dict(**counts, size=len(jpeg), receipt=self.receipt, phase=self.phase)).encode()+b'\n'
            self.sock.sendall(header+jpeg)
            data = bytearray()
            while not data.endswith(b'\n'):
                part = self.sock.recv(4096)
                if not part or len(data)>4096:
                    raise ConnectionError('worker disconnected')
                data.extend(part)
            reply = json.loads(data)
            self.sock.settimeout(2)
            self.receipt = None
            self.version = reply['rev']
            self.polling = reply.get('poll', False)
        except (OSError, ValueError, KeyError) as exc:
            print('CONTROL restarting:', exc, flush=True)
            self.stop()
            self.restart = True
            self.retry = monotonic()+2
            self.version = None
            reply = {}
        self.advance(env, reply)

    def service_motion(self, env):
        moving = self.motion is not None
        if not moving and (not self.polling or monotonic() < self.next_poll or self.receipt):
            return
        reply = {}
        try:
            if self.worker:
                self.sock.sendall(b'{"size":0}\n')
                data = bytearray()
                while not data.endswith(b'\n'):
                    block = self.sock.recv(4096)
                    if not block or len(data) > 4096:
                        raise ConnectionError('worker disconnected')
                    data.extend(block)
                reply = json.loads(data)
                self.version = reply['rev']
                self.polling = reply.get('poll', False)
                self.next_poll = monotonic() + self.poll_interval
        except (OSError, ValueError, KeyError):
            self.stop()
            self.restart = True
            self.version = None
            self.polling = False
            reply = {}
        self.advance(env, reply)

    def advance(self, env, reply):
        try:
            if reply.get('reset') and not reply.get('action'):
                if self.motion is not None:
                    self.receipt = dict(rev=self.version, error='Wait for the motion to finish before resetting.')
                    return
                self.owner = (self.worker.pid, self.version)
                from peripheral_reset import reset
                self.finish(result=reset(env))
                return
            if self.motion is not None and reply.get('action'):
                self.receipt = dict(rev=self.version, error='Finishing the previous motion. Try again shortly.')
            if self.motion is None and reply.get('action'):
                self.owner = (self.worker.pid, self.version)
                self.motion = self.execute(env, *reply['action'])
            if self.motion is not None:
                self.phase = next(self.motion)
        except StopIteration as end:
            self.finish(result=end.value)
        except Exception as exc:
            self.finish(error=str(exc))

    def finish(self, **info):
        print('ACTION', self.owner, info, flush=True)
        self.motion = self.phase = None
        if self.worker and self.owner[0] == self.worker.pid:
            self.receipt = dict(rev=self.owner[1], **info)

    def execute(self, env, command, args):
        def current():
            return self.worker is not None and self.owner == (self.worker.pid, self.version)
        if hasattr(env, 'dual'):
            if command != 'dual_x5':
                raise ValueError('Expected a dual X5 action')
            return (yield from env.dual.execute(args, current))
        if hasattr(env, 'execute_hand'):
            if command != 'robot_step':
                raise ValueError('Expected a dexterous hand action')
            return (yield from env.execute_hand(args, self.config['runtime']['motion_slice_ms']/1000, current))
        if (command != 'move' or len(args) != 3 or not all(type(v) is int for v in args)
                or not 0 < math.hypot(*args) <= 80):
            raise ValueError('Unknown action or displacement out of range.')
        import pointing
        return (yield from pointing.execute(env, command, args,
                                           self.config['runtime']['motion_slice_ms']/1000, current))
