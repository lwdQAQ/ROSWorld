import base64
from pathlib import Path


PACKAGES = ('libid3tag0','libimlib2','libobt2v5','libobrender32v5','openbox','tint2')


def install(bridge, packages):
    blobs = {}
    for name in PACKAGES:
        path, = packages.glob(name + '_*_amd64.deb')
        blobs[path.name] = base64.b64encode(path.read_bytes()).decode()
    code = '''import base64, hashlib, subprocess, pathlib, os
root = pathlib.Path(os.environ['XDG_RUNTIME_DIR']) / 'eye-desktop'
root.mkdir(exist_ok=True, mode=0o700)
os.chdir(root)
for name, blob in packages.items():
    data = base64.b64decode(blob)
    meta = subprocess.check_output(['apt-cache','show',name.split('_')[0]],text=True)
    if 'SHA256: '+hashlib.sha256(data).hexdigest() not in meta.splitlines():
        raise RuntimeError('Package does not match guest Ubuntu index: '+name)
    pathlib.Path(name).write_bytes(data)
    subprocess.run(['dpkg-deb','-x',name,'.'],check=True)
for app in ('openbox','tint2'):
    libs = subprocess.check_output(['ldd','usr/bin/'+app], env=dict(os.environ,LD_LIBRARY_PATH=str(root/'usr/lib/x86_64-linux-gnu')),text=True)
    if 'not found' in libs: raise RuntimeError(libs)
print(root)
'''
    return bridge.execute('packages='+repr(blobs)+'\n'+code, timeout_s=100)


def start_cursor(radius):
    if type(radius) is not int or not 20 <= radius <= 90:
        raise ValueError('cursor_radius_px must be 20–90 or 0 to disable')
    source = Path(__file__).with_name('guest_cursor.py').read_text()
    return f"""import subprocess as sp, os, pathlib
root = pathlib.Path(os.environ['XDG_RUNTIME_DIR'])/'eye-desktop'
root.mkdir(exist_ok=True,mode=0o700)
script = root/'guest_cursor.py'
script.write_text({source!r})
with (root/'cursor.log').open('w') as log:
    proc = sp.Popen(['/usr/bin/python3', str(script), '{radius}'], start_new_session=True,
                    stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT)
(root/'cursor.pid').write_text(str(proc.pid))
"""


def start_dock():
    source = Path(__file__).with_name('guest_dock.py').read_text()
    return f"""import subprocess as sp, os, pathlib
root = pathlib.Path(os.environ['XDG_RUNTIME_DIR'])/'eye-desktop'
script = root/'guest_dock.py'
script.write_text({source!r})
with (root/'dock.log').open('w') as log:
    proc = sp.Popen(['/usr/bin/python3', str(script)], start_new_session=True,
                    stdin=sp.DEVNULL, stdout=log, stderr=sp.STDOUT)
(root/'dock.pid').write_text(str(proc.pid))
"""
