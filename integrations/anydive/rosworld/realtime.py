import asyncio
import base64
import aiohttp
from terra import api_base


def session_update(settings):
    return dict(
        type="session.update",
        session=dict(
            type="realtime",
            audio={
                "input": dict(
                    format={"type": "audio/pcm", "rate": 24000},
                    transcription={"model": settings['transcription_model']},
                    turn_detection=dict(
                        type="server_vad",
                        silence_duration_ms=settings['silence_ms'],
                        create_response=False,
                        interrupt_response=False,
                    ),
                )
            },
        ),
    )


class Live:
    def __init__(self, demo, browser):
        self.demo = demo
        self.browser = browser
        self.settings = demo.config['openai']
        self.revision = None
        self.segments = {}
        self.turns = []

    async def emit(self, text):
        await self.browser.send_json({'text': text})

    async def microphone(self, ws):
        async for message in self.browser:
            if message.type != aiohttp.WSMsgType.BINARY:
                break
            pcm = message.data
            if not pcm or len(pcm) > 1920 or len(pcm) % 2:
                raise ValueError('Invalid PCM16 chunk')
            await ws.send_json(dict(type='input_audio_buffer.append',
                                    audio=base64.b64encode(pcm).decode()))

    async def handle(self, event):
        kind = event['type']
        if kind == 'error':
            print('Realtime', event['error'].get('code'), flush=True)
            raise RuntimeError('Realtime transcription failed.')
        item = event.get('item_id')
        if kind == 'input_audio_buffer.speech_started':
            if self.revision != self.demo.rev:
                self.segments.clear()
                self.turns.clear()
            self.revision = self.demo.rev
            self.segments[item] = None
            await self.emit('Listening…')
            return
        if item not in self.segments or self.revision != self.demo.rev:
            return
        if kind == 'input_audio_buffer.speech_stopped':
            await self.emit('Transcribing…')
            return
        if kind == 'conversation.item.input_audio_transcription.failed':
            self.segments.clear()
            await self.emit('Transcription failed. Continuing the current task.')
            return
        if kind != 'conversation.item.input_audio_transcription.completed':
            return
        self.segments[item] = event['transcript']
        if any(text is None for text in self.segments.values()):
            return
        parts = [text for text in self.segments.values() if text and text.strip()]
        self.segments.clear()
        if not parts:
            await self.emit('No speech detected. Still listening…')
            return
        self.turns.extend(parts)
        self.revision = self.demo.instruct(parts[-1], voice_context=self.turns[:-1], preceding=parts[:-1])
        await self.browser.send_json({'text': ''.join(parts), 'transcript': True})

    async def receive(self, ws):
        async for message in ws:
            if message.type != aiohttp.WSMsgType.TEXT:
                break
            await self.handle(message.json())
        raise ConnectionError("Realtime closed")

    async def run(self):
        reason = "Realtime disconnected. Restart voice input."
        try:
            async with asyncio.timeout(self.settings['session_timeout_s']):
                async with self.demo.cloud.ws_connect(
                    api_base().replace('http', 'ws', 1) + '/realtime',
                    params={'model': self.settings['voice_model']},
                    heartbeat=20,
                    timeout=aiohttp.ClientWSTimeout(ws_close=1),
                ) as ws:
                    await ws.send_json(session_update(self.settings))
                    async with asyncio.timeout(8):
                        while True:
                            event = await ws.receive_json()
                            if event["type"] == "session.updated":
                                break
                            await self.handle(event)
                    await self.browser.send_json({'ready': True, 'text': 'Listening. Speak when ready.'})
                    tasks = [
                        asyncio.create_task(fn(ws))
                        for fn in (self.microphone, self.receive)
                    ]
                    try:
                        done, _ = await asyncio.wait(
                            tasks, return_when=asyncio.FIRST_COMPLETED
                        )
                        for task in done:
                            task.result()
                    finally:
                        for task in tasks:
                            task.cancel()
                        await asyncio.gather(*tasks, return_exceptions=True)
        except asyncio.TimeoutError:
            reason = "Voice session expired. Restart voice input."
        except aiohttp.WSServerHandshakeError as exc:
            reason = f'Realtime connection failed: HTTP {exc.status}'
        except Exception as exc:
            print("live error", type(exc).__name__, flush=True)
        if not self.browser.closed:
            await self.browser.send_json({'error': True, 'text': reason})
