import asyncio
import base64
import json
import os
import re
import socket

import aiohttp
from benchmark_protocol import JsonBlockProtocol
from pathlib import Path
from urllib.parse import urlsplit


def api_base():
    base = os.environ.get('OPENAI_BASE_URL', 'https://api.openai.com/v1').rstrip('/')
    url = urlsplit(base)
    if url.scheme != 'https' and not (url.scheme == 'http' and url.hostname in {'localhost', '127.0.0.1'}):
        raise ValueError('OPENAI_BASE_URL must use HTTPS or a loopback tunnel')
    if not url.hostname or url.username or url.password or url.query or url.fragment:
        raise ValueError('Invalid OPENAI_BASE_URL')
    return base


class OpenAITunnel(aiohttp.abc.AbstractResolver):
    def __init__(self, port):
        self.port = int(port)
        if not 1 <= self.port <= 65535 or api_base() != 'https://api.openai.com/v1':
            raise ValueError('Use OPENAI_TUNNEL_PORT only with the official OpenAI endpoint')

    async def resolve(self, host, port=0, family=socket.AF_INET):
        if (host, port) != ('api.openai.com', 443):
            raise OSError('Unexpected tunnel destination')
        return [dict(hostname=host, host='127.0.0.1', port=self.port,
                     family=socket.AF_INET, proto=socket.IPPROTO_TCP, flags=0)]

    async def close(self):
        pass


def session(key=None):
    tunnel = os.getenv('OPENAI_TUNNEL_PORT')
    connector = aiohttp.TCPConnector(resolver=OpenAITunnel(tunnel)) if tunnel else None
    return aiohttp.ClientSession(
        connector=connector, trust_env=not tunnel, read_bufsize=262144,
        headers={'Authorization': 'Bearer ' + key} if key else {},
        timeout=aiohttp.ClientTimeout(total=None, sock_connect=10))


def read_key(path=None):
    key = os.getenv("OPENAI_API_KEY", "").strip()
    if not key and path:
        try:
            lines = Path(path).read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeError):
            raise ValueError("Could not read ANYDIVE_KEY_FILE.") from None
        for line in lines:
            line = line.strip().removeprefix("export ").strip()
            name, sep, value = line.partition("=")
            if sep and name.strip() == "OPENAI_API_KEY":
                key = value.strip().strip("'\"")
                break
            if line.startswith("sk-"):
                key = line
                break
    if not re.fullmatch(r"sk-[a-zA-Z0-9_-]+", key):
        raise ValueError("Set OPENAI_API_KEY or ANYDIVE_KEY_FILE to a valid key.")
    return key


async def complete(events, early=None):
    chunks = []
    async for event in events:
        kind = event["type"]
        if kind == "response.output_text.delta":
            chunks.append(event["delta"])
            if early and early(''.join(chunks)):
                return ''.join(chunks)
        if kind == "response.completed":
            if event["response"]["status"] != "completed" or not chunks:
                break
            return "".join(chunks).strip()
        if kind in {"response.failed", "response.incomplete", "error"}:
            break
    raise ValueError("Stopped because the model response was incomplete.")


async def sse(resp):
    if resp.status != 200 or resp.content_type != "text/event-stream":
        raise ValueError(f"Decision request failed: HTTP {resp.status}")
    async for line in resp.content:
        if line.startswith(b"data:"):
            data = line[5:].strip()
            if data and data != b"[DONE]":
                yield json.loads(data)


class RequestBody(aiohttp.payload.JsonPayload):
    def __init__(self, data, on_sent):
        super().__init__(data)
        self.on_sent = on_sent

    async def write(self, writer):
        await super().write(writer)
        self._sent()

    async def write_with_length(self, writer, content_length):
        await super().write_with_length(writer, content_length)
        self._sent()

    def _sent(self):
        if self.on_sent:
            callback, self.on_sent = self.on_sent, None
            callback()


def video_turn(video, state, prior, name, event_notes):
    notes = ['User says: ' + text for text in prior]
    text = JsonBlockProtocol.turn_text(state, event_notes=[*notes, *event_notes])
    blocks = [{'type': 'input_text', 'text': text}]
    omitted = 0
    for stamp, frame in video:
        label = f'[{name} @ t={stamp:.2f}s]' if len(video) > 1 else f'[{name}]'
        blocks.append({'type': 'input_text', 'text': label})
        if frame is None:
            omitted += 1
        else:
            blocks.append(image_part(frame))
    if omitted:
        blocks.append({'type': 'input_text', 'text': f'[{omitted} historical camera frame(s) omitted]'})
    return dict(role='user', content=blocks)


def build_turns(feedback, observations):
    turns = []
    for video, state, answer, prior, notes in observations:
        turns.append(video_turn(video, state, prior, feedback['views'], notes))
        turns.append(dict(role='assistant', content=answer))
    turns.append(video_turn(feedback['video'], feedback['state'], feedback['prior_speech'], feedback['views'],
                            feedback['event_notes']))
    return turns


async def decide(http, settings, instructions, feedback, on_sent, observations, complete_action):
    turns = build_turns(feedback, observations)
    data = dict(model=settings['decision_model'], store=False, stream=True,
                reasoning={'effort': settings.get('reasoning_effort', 'none')}, instructions=instructions,
                max_output_tokens=settings['max_output_tokens'],
                input=turns)
    async with asyncio.timeout(settings['request_timeout_s']):
        async with http.post(api_base() + '/responses', data=RequestBody(data, on_sent),
                             allow_redirects=False) as response:
            early = complete_action if settings.get('early_dispatch_on_json') else None
            return await complete(sse(response), early)


def image_part(jpeg):
    return {'type': 'input_image', 'image_url': 'data:image/jpeg;base64,' + base64.b64encode(jpeg).decode()}
