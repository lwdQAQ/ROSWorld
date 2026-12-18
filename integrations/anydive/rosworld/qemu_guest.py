from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import time
from urllib.request import Request, urlopen


CODE = Path(os.getenv('ROSWORLD_QWEN_OVMF_CODE', '/usr/share/OVMF/OVMF_CODE_4M.fd'))
VARS = Path(os.getenv('ROSWORLD_QWEN_OVMF_VARS', '/usr/share/OVMF/OVMF_VARS_4M.fd'))
QEMU = os.getenv('ROSWORLD_NATIVE_QEMU', 'qemu-system-x86_64')


class Guest:
    def __init__(self, run, image, vnc):
        self.run = run
        self.image = image.resolve()
        self.vnc = vnc
        self.proc = None
        self.ports = {}

    def start(self):
        vm = self.run / 'vm'
        vm.mkdir(mode=0o700)
        disk = vm / 'guest.qcow2'
        subprocess.run(['qemu-img', 'create', '-q', '-f', 'qcow2', '-F', 'qcow2',
                        '-b', str(self.image), str(disk)], check=True)
        firmware = vm / 'vars.fd'
        shutil.copyfile(VARS, firmware)
        with (self.run.parent / '.eye-ports.lock').open('a') as lock, (vm / 'qemu.log').open('wb') as log:
            fcntl.flock(lock, fcntl.LOCK_EX)
            with ExitStack() as stack:
                for guest in (5000, 8006, 9222, 8080):
                    sock = stack.enter_context(socket.socket())
                    sock.bind(('127.0.0.1', 0))
                    self.ports[guest] = sock.getsockname()[1]
            forwards = ','.join(f'hostfwd=tcp:127.0.0.1:{host}-10.0.2.15:{guest}'
                                for guest, host in self.ports.items())
            args = [QEMU, '-name', self.run.name, '-machine', 'q35,smm=off,graphics=off,vmport=off,hpet=off',
                    '-accel', 'tcg,thread=multi', '-cpu', 'max', '-smp', '4', '-m', '4G',
                    '-display', 'none', '-vga', 'virtio', '-vnc', f'unix:{self.vnc}',
                    '-device', 'qemu-xhci,id=xhci', '-device', 'usb-tablet',
                    '-netdev', 'user,id=net0,' + forwards, '-device', 'virtio-net-pci,romfile=,netdev=net0',
                    '-drive', f'file={disk},if=virtio,format=qcow2', '-pflash', str(CODE), '-pflash', str(firmware)]
            self.proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log,
                                         stderr=subprocess.STDOUT, start_new_session=True)
            state = dict(kind='qemu', pid=self.proc.pid, name=self.run.name, ports=self.ports,
                         boot_image=str(disk), base_image=str(self.image), task_id='eye-sync')
            (self.run / 'vm_qemu_state.json').write_text(json.dumps(state) + '\n')
            self.url = f'http://127.0.0.1:{self.ports[5000]}'
            self._wait_ready()

    def _wait_ready(self):
        req = Request(self.url + '/execute', b'{"command":["wmctrl","-m"]}',
                      {'Content-Type': 'application/json'})
        deadline = time.monotonic() + float(os.getenv('ROSWORLD_QWEN_BOOT_WAIT', '300'))
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f'QEMU exited; see {self.run}/vm/qemu.log')
            try:
                with urlopen(req, timeout=4) as response:
                    reply = json.load(response)
                if reply.get('returncode') == 0 and 'Name:' in reply.get('output', ''):
                    return
            except (OSError, ValueError):
                pass
            time.sleep(1)
        raise TimeoutError(f'Guest desktop did not start; see {self.run}/vm/qemu.log')

    def close(self):
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
