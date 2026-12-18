"""Record only the live dashboard's frame stream, without control privileges."""
import argparse
import asyncio
from pathlib import Path
import subprocess
import time

import aiohttp


async def record(output, port, limit):
    url = f'http://127.0.0.1:{port}'
    command = ['ffmpeg', '-nostdin', '-loglevel', 'error', '-n', '-f', 'image2pipe',
               '-framerate', '2.5', '-vcodec', 'mjpeg', '-threads', '2', '-i', '-',
               '-vf', 'scale=1920:1280:flags=lanczos,fps=25,format=yuv420p',
               '-c:v', 'libx264', '-threads', '6', '-preset', 'veryfast', '-crf', '16',
               '-movflags', '+faststart', str(output)]
    async with aiohttp.ClientSession() as client:
        async with client.ws_connect(url+'/frames', origin=url) as ws:
            with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
                started = time.monotonic()
                written = 0
                previous = None
                try:
                    while time.monotonic()-started < limit and not output.with_suffix('.stop').exists():
                        jpeg = await ws.receive_bytes(timeout=8)
                        await ws.send_str('next')
                        slot = round((time.monotonic()-started)*2.5)
                        while written < slot and previous:
                            encoder.stdin.write(previous)
                            written += 1
                        if written <= slot:
                            encoder.stdin.write(jpeg)
                            written += 1
                        if previous is None:
                            print('Recording', output, flush=True)
                        previous = jpeg
                finally:
                    encoder.stdin.close()
                if encoder.wait():
                    raise RuntimeError('ffmpeg failed')
                print(written, 'frames', written/2.5, 'seconds', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--port', type=int, default=8772)
    parser.add_argument('--seconds', type=int, default=900)
    args = parser.parse_args()
    asyncio.run(record(args.output, args.port, args.seconds))
