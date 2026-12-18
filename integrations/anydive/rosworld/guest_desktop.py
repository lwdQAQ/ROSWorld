from pathlib import Path
import os
import subprocess as sp

runtime = Path(os.environ['XDG_RUNTIME_DIR'])
root = runtime / 'eye-desktop'
service = 'org.gnome.Shell@x11.service'
folder = runtime/'systemd/user'/f'{service}.d'
folder.mkdir(parents=True, exist_ok=True)
(folder/'eye.conf').write_text(f'''[Unit]
RefuseManualStart=no
RefuseManualStop=no
[Service]
Type=simple
ExecStart=
ExecStart={root}/usr/bin/openbox --replace --config-file {root}/etc/xdg/openbox/rc.xml
Environment=LD_LIBRARY_PATH={root}/usr/lib/x86_64-linux-gnu
Environment=XDG_DATA_DIRS={root}/usr/share:/usr/local/share:/usr/share
Environment=XDG_CONFIG_DIRS={root}/etc/xdg:/etc/xdg
''')
sp.run(['systemctl','--user','daemon-reload'],check=True)
sp.run(['systemctl','--user','restart',service],check=True)
sp.run(['xset','s','off'])
sp.run(['xsetroot','-solid','#482740'])
env = dict(os.environ, LD_LIBRARY_PATH=str(root/'usr/lib/x86_64-linux-gnu'),
           XDG_DATA_DIRS=f'{root}/usr/share:/usr/local/share:/usr/share',
           XDG_CONFIG_DIRS=f'{root}/etc/xdg:/etc/xdg')
sp.Popen([str(root/'usr/bin/tint2'),'-c',str(root/'etc/xdg/tint2/tint2rc')],env=env,
         start_new_session=True,stdin=sp.DEVNULL,stdout=sp.DEVNULL,stderr=sp.DEVNULL)

from Xlib import display, X
from PIL import Image, ImageOps
client = display.Display()
screen = client.screen()
size = (screen.width_in_pixels, screen.height_in_pixels)
wall = ImageOps.fit(Image.open('/usr/share/backgrounds/warty-final-ubuntu.png').convert('RGB'), size)
pixmap = screen.root.create_pixmap(*size, screen.root_depth)
gc = pixmap.create_gc()
pixmap.put_pil_image(gc, 0, 0, wall)
screen.root.change_attributes(background_pixmap=pixmap)
screen.root.clear_area()
client.sync()
client.close()
