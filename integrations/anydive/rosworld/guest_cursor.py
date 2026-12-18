import sys
import gi
gi.require_version('Gtk', '3.0')
from gi.repository import Gtk, Gdk, GLib
import cairo

radius = int(sys.argv[1])
size = 2 * radius + 1
window = Gtk.Window(type=Gtk.WindowType.POPUP)
window.set_accept_focus(False)
window.set_focus_on_map(False)
window.set_keep_above(True)
window.set_app_paintable(True)
window.set_default_size(size, size)
window.realize()
surface = window.get_window()
surface.set_pass_through(True)
surface.input_shape_combine_region(cairo.Region(), 0, 0)
mask = cairo.Region()
for y in range(-radius, radius + 1):
    for x in range(-radius, radius + 1):
        d = x*x + y*y
        if (radius-12)**2 <= d <= radius**2 or d <= 8**2:
            mask.union(cairo.RectangleInt(x+radius, y+radius, 1, 1))
surface.shape_combine_region(mask, 0, 0)

def paint(_, cr):
    cr.set_source_rgb(0, 0, 0)
    cr.paint()
    cr.set_source_rgb(1, 0.94, 0)
    cr.set_line_width(6)
    cr.arc(radius+.5, radius+.5, radius-6, 0, 6.284)
    cr.stroke()
    cr.arc(radius+.5, radius+.5, 5, 0, 6.284)
    cr.fill()

pointer = surface.get_display().get_default_seat().get_pointer()
last = None

def follow():
    global last
    _, x, y = pointer.get_position()
    if last != (x,y):
        window.move(x-radius, y-radius)
        surface.raise_()
        surface.get_display().flush()
        last = (x,y)
    return True

window.connect('draw',paint)
follow()
window.show_all()
GLib.timeout_add(16, follow)
print('Cursor ready',flush=True)
Gtk.main()
