import gi
gi.require_version('Gtk', '3.0')
gi.require_version('GdkX11', '3.0')
from gi.repository import Gtk, Gdk, GdkX11, Gio, GLib

css = Gtk.CssProvider()
css.load_from_data(b'''
window {background: #271d29; color: white;}
button {background: transparent; color: white; border: 0; box-shadow: none;
        padding: 4px; font: 16px Ubuntu; text-shadow: none; border-radius: 10px;}
button:hover {background: #554757;}
button:focus {background: #0968a0; box-shadow: inset 0 0 0 3px #79e3ff;}
button:active {background: #e95420;}
#heading {font: bold 25px Ubuntu; padding: 12px;}
''')
Gtk.StyleContext.add_provider_for_screen(Gdk.Screen.get_default(), css, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)
mon = Gdk.Display.get_default().get_primary_monitor().get_geometry()
width, height = 124, mon.height - 30
bar = Gtk.Window(title='Ubuntu Applications')
bar.set_type_hint(Gdk.WindowTypeHint.DOCK)
bar.set_decorated(False)
bar.set_accept_focus(True)
bar.set_keep_above(True)
bar.set_skip_taskbar_hint(True)
bar.set_default_size(width, height)
bar.move(0, 0)
column = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=2, margin=4)
bar.add(column)
menu = Gtk.Window(title='Applications')
menu.set_decorated(False)
menu.set_skip_taskbar_hint(True)
menu.set_type_hint(Gdk.WindowTypeHint.UTILITY)
menu.set_default_size(mon.width-width, height)
menu.move(width, 0)
menu.connect('delete-event', lambda w,e: w.hide_on_delete())
menu.connect('focus-out-event', lambda w,e: w.hide())
menu.connect('key-press-event', lambda w,e: w.hide() if e.keyval == Gdk.KEY_Escape else False)
box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12, margin=18)
menu.add(box)
heading = Gtk.Label(label='Applications', name='heading')
box.pack_start(heading, False, False, 0)
grid = Gtk.Grid(column_homogeneous=True, row_homogeneous=True, column_spacing=8, row_spacing=4)
box.pack_start(grid, True, True, 0)

def launch(_, app):
    menu.hide()
    try:
        app.launch([], Gdk.Display.get_default().get_app_launch_context())
    except GLib.Error as error:
        message = Gtk.MessageDialog(message_type=Gtk.MessageType.ERROR, buttons=Gtk.ButtonsType.CLOSE, text=str(error))
        message.run()
        message.destroy()

def tile(name, icon, size):
    button = Gtk.Button()
    content = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=4)
    image = Gtk.Image.new_from_gicon(icon or Gio.ThemedIcon.new('application-x-executable'), Gtk.IconSize.DIALOG)
    image.set_pixel_size(size)
    content.pack_start(image, False, False, 0)
    caption = Gtk.Label(label=name)
    caption.set_max_width_chars(12 if size == 52 else 21)
    caption.set_ellipsize(3)
    content.pack_start(caption, False, False, 0)
    button.add(content)
    button.set_tooltip_text(name)
    return button

favorites = ['org.gnome.Nautilus', 'org.gnome.gedit', 'google-chrome', 'libreoffice-writer',
             'libreoffice-calc', 'org.gnome.Calculator', 'org.gnome.Terminal']
apps = {a.get_id(): a for a in Gio.AppInfo.get_all() if a.should_show()}
for key in favorites:
    app = Gio.DesktopAppInfo.new(key+'.desktop')
    if not app: continue
    apps[app.get_id()] = app
    item = tile(app.get_name().replace('LibreOffice ',''), app.get_icon(), 52)
    item.connect('clicked', launch, app)
    column.pack_start(item, False, False, 0)

all_apps = sorted(apps.values(), key=lambda a:a.get_name().lower())
pages = [all_apps[i:i+40] for i in range(0,len(all_apps),40)]
nav = Gtk.Box(spacing=12, halign=Gtk.Align.CENTER)
box.pack_end(nav, False, False, 0)
def show_page(_, index):
    for child in grid.get_children(): grid.remove(child)
    for n, app in enumerate(pages[index]):
        item = tile(app.get_name(), app.get_icon(), 70)
        item.connect('clicked', launch, app)
        grid.attach(item, n%8, n//8, 1, 1)
    grid.show_all()
    heading.set_text(f'Applications    {index+1} / {len(pages)}')
for n in range(len(pages)):
    button = Gtk.Button(label=f'  Page {n+1}  ')
    button.connect('clicked',show_page,n)
    nav.add(button)

def toggle(_):
    if menu.get_visible():
        menu.hide()
    else:
        show_page(None,0)
        menu.show_all()
        menu.move(width,0)
        menu.present()

button = tile('Show Apps', Gio.ThemedIcon.new('view-app-grid-symbolic'), 52)
button.connect('clicked',toggle)
column.pack_end(button, False, False, 0)
bar.show_all()
bar.move(0,0)
bar.set_focus_visible(True)
bar.present()
bar.get_window().focus(Gdk.CURRENT_TIME)

import ctypes as C
x = C.CDLL('libX11.so.6')
x.XOpenDisplay.restype = C.c_void_p
d = C.c_void_p(x.XOpenDisplay(None))
x.XInternAtom.restype = C.c_ulong
bar.get_display().sync()
for atom,values in [(b'_NET_WM_STRUT',[bar.get_allocated_width(),0,0,0]),(b'_NET_WM_STRUT_PARTIAL',[bar.get_allocated_width(),0,0,0,0,height-1,0,0,0,0,0,0])]:
    x.XChangeProperty(d, C.c_ulong(bar.get_window().get_xid()), x.XInternAtom(d,atom,0),6,32,0,(C.c_ulong*len(values))(*values),len(values))
x.XCloseDisplay(d)
print('Dock ready',len(all_apps),flush=True)
Gtk.main()
