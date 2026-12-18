from io import BytesIO
import socket
from struct import pack, unpack

from PIL import Image


class DesktopCapture:
    def __init__(self, path, timeout, quality=95, *, refresh_session=False):
        self.refresh_session = refresh_session
        self.quality = quality
        self.path = str(path)
        self.timeout = timeout
        self.connection = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if self.connection is not None:
            self.connection.close()
            self.connection = None

    def receive(self, size):
        data = bytearray(size)
        view = memoryview(data)
        while view:
            count = self.connection.recv_into(view)
            if count == 0:
                raise ConnectionError('QEMU closed the framebuffer socket')
            view = view[count:]
        return data

    def connect(self):
        self.connection = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.connection.settimeout(self.timeout)
        self.connection.connect(self.path)
        if self.receive(12) != b'RFB 003.008\n':
            raise RuntimeError('Expected RFB 3.8 from QEMU')
        self.connection.sendall(b'RFB 003.008\n')
        count = self.receive(1)[0]
        if not count or 1 not in self.receive(count):
            raise RuntimeError('Expected a private QEMU socket without VNC authentication')
        self.connection.sendall(b'\x01')
        if unpack('!I', self.receive(4))[0] != 0:
            raise RuntimeError('QEMU rejected the VNC connection')
        self.connection.sendall(b'\x01')
        width, height, name_size = unpack('!HH16xI', self.receive(24))
        self.receive(name_size)
        self.resize(width, height)
        self.connection.sendall(pack('!B3xBBBBHHHBBB3x', 0, 32, 24, 0, 1, 255, 255, 255, 16, 8, 0))
        self.connection.sendall(pack('!BxHii', 2, 2, 0, -223))

    def resize(self, width, height):
        if not 1 <= width <= 4096 or not 1 <= height <= 4096:
            raise RuntimeError(f'Unexpected framebuffer size: {width}x{height}')
        self.frame = Image.new('RGB', (width, height))

    def screenshot(self):
        try:
            if self.refresh_session:
                self.close()
            if self.connection is None:
                self.connect()
            while True:
                self.connection.sendall(pack('!BBHHHH', 3, 0, 0, 0, *self.frame.size))
                while True:
                    kind = self.receive(1)[0]
                    if kind == 0:
                        break
                    if kind == 2:
                        continue
                    if kind == 3:
                        size = unpack('!3xI', self.receive(7))[0]
                        self.receive(size)
                        continue
                    raise RuntimeError(f'Unexpected QEMU frame message: {kind}')
                rectangles = unpack('!xH', self.receive(3))[0]
                resized = False
                for _ in range(rectangles):
                    x, y, width, height, encoding = unpack('!HHHHi', self.receive(12))
                    if encoding == -223:
                        self.resize(width, height)
                        resized = True
                        continue
                    if encoding != 0 or x + width > self.frame.width or y + height > self.frame.height:
                        raise RuntimeError('Invalid raw QEMU framebuffer rectangle')
                    data = self.receive(width * height * 4)
                    rectangle = Image.frombytes('RGB', (width, height), bytes(data), 'raw', 'BGRX')
                    self.frame.paste(rectangle, (x, y))
                if not resized:
                    break
        except (OSError, RuntimeError):
            self.close()
            raise
        output = BytesIO()
        self.frame.save(output, 'JPEG', quality=self.quality, subsampling=0)
        return output.getvalue()
