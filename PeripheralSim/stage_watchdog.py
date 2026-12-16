"""Opt-in stages for new trials; never included in model observations."""
import faulthandler
import fcntl
import json
import os
from pathlib import Path
import signal
import time

_stream = None
_root = None
_identity = None


def write(path, value):
    temp = path.with_name(path.name + '.%s.tmp' % os.getpid())
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def install():
    global _root, _identity, _stream
    value = os.environ.get('ROSWORLD_WATCHDOG_DIR')
    if not value:
        return
    import psutil
    _root = Path(value)
    _root.mkdir(parents=True, exist_ok=True)
    _identity = {'pid': os.getpid(), 'create_time': psutil.Process().create_time()}
    _stream = (_root / ('stack-%s.log' % os.getpid())).open('a')
    faulthandler.enable(_stream)
    faulthandler.register(signal.SIGUSR1, file=_stream, all_threads=True)
    mark('worker_boot')


def mark(phase):
    if _root is None:
        return
    with (_root / 'startup_guard.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        value = dict(_identity, phase=phase, entered_at=time.time(), stack_handler_registered=True)
        if phase in ('calling_model', 'executing_action'):
            # Persist before any model I/O/action. Supervisor holds the same lock
            # across its final pre-API check and process-tree termination.
            write(_root / 'model_execution_started.json', value)
        write(_root / ('stage-%s.json' % os.getpid()), value)
