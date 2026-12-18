import asyncio
import base64
from collections import deque
from datetime import datetime, timezone, timedelta
import aiohttp
from aiohttp import web
from terra import read_key, decide, session
from realtime import Live
from benchmark_protocol import JsonBlockProtocol
from x5_stream import is_fine_action, compensate_action_delta
from x5_gate import AdaptiveFrameGate, CameraFrame, VideoFramePacket
from x5_spec import ROBODOJO_ACTION_SCHEMA, ROBODOJO_ENVIRONMENT_PROMPT
import json
import math
import os
from pathlib import Path
import re
from threading import Lock, Thread
from time import monotonic

import httpx
from io import BytesIO
from PIL import Image
import franka_stream



BRAND_ASSETS = ('/anydive-dark.svg', '/anydive-icon.svg')
BRAND_MEDIA = Path(__file__).resolve().parent / 'media'

SCHEMA = {'probe': ('x', 'y', 'z')}
MAX_PROBE_RANGE_RETRIES = 2
ENVIRONMENT = """Probe state is displacement since the start of this instruction. Each action is relative to the current position.
In TOP, +x is right and +y is up. +z is away from the desk.
Each action must satisfy sqrt(x² + y² + z²) <= 8 cm, including after rounding each axis to 0.1 cm.
Split longer moves into smaller steps and check the new observation after each one."""


X5_ENVIRONMENT = (ROBODOJO_ENVIRONMENT_PROMPT.split('Ending:')[0] +
                  'Answer format:' + ROBODOJO_ENVIRONMENT_PROMPT.split('Answer format:')[1])


HAND_PROMPT = """Control two Franka arms with Inspire hands by physical contact using the four views
and measured state in arms.left and arms.right. In TOP +x is right, +y toward the monitor, +z up.
Return one fenced json block containing one ROSWorld robot_step. Use these fields:
skill: "robot_step"; seconds: duration from 0.05 to 1.0; arms: object keyed by "left", "right" or both.
Each commanded arm contains arm_delta and hand_targets. arm_delta is [dx,dy,dz,rx,ry,rz] relative to
its measured wrist in world axes (translation norm <=0.08 metres, rotation vector norm <=0.35 radians).
hand_targets is a six-element array of absolute radians in hand_joint_names order: thumb yaw, thumb pitch,
index, middle, ring, pinky. Use each side's hand_limits_rad and retain hand_target_rad for unchanged joints.
Use the visible keyboard, mouse and monitor for task feedback.
Task: {instruction}"""


class ProbeRangeError(ValueError):
    pass


def parse_command(text, dual=False, hand=False):
    if hand:
        blocks = JsonBlockProtocol.JSON_BLOCK_PATTERN.findall(text.rpartition('</think>')[2])
        if len(blocks) != 1:
            raise ValueError('Expected one fenced hand action')
        action = json.loads(blocks[0])
        if not isinstance(action, dict) or action.get('skill') != 'robot_step':
            raise ValueError('Expected robot_step')
        return 'robot_step', action
    if dual:
        return 'dual_x5', JsonBlockProtocol.extract_action(text, ROBODOJO_ACTION_SCHEMA)

    action = JsonBlockProtocol.extract_action(text, SCHEMA)['probe']
    values = [action[k] for k in SCHEMA['probe']]
    if math.hypot(*values) > 8:
        raise ProbeRangeError('Probe displacement exceeds 8 cm.')
    axes = tuple(round(v * 10) for v in values)
    if math.hypot(*axes) > 80:
        raise ProbeRangeError('Rounded displacement exceeds 8 cm.')
    return 'move', axes


async def first_command(client, model, prompt, frame, feedback, dual, hand=False):
    base = os.environ[model['base_url_env']].rstrip('/')
    image = base64.b64encode(frame).decode('ascii')
    payload = {
        'model': os.environ[model['model_id_env']], 'stream': True,
        'temperature': model['temperature'], 'max_tokens': model['max_output_tokens'],
        'chat_template_kwargs': {'enable_thinking': model['thinking'],
                                 'reasoning_effort': 'medium' if model['thinking'] else 'none'},
        'messages': [{'role': 'system', 'content': prompt}, {'role': 'user', 'content': [
            {'type': 'text', 'text': JsonBlockProtocol.turn_text(feedback['state'], event_notes=feedback['event_notes'])},
            {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + image}},
        ]}],
    }
    headers = {'Content-Type': 'application/json', 'Accept': 'text/event-stream'}
    token = os.environ.get(model['api_key_env'])
    if token:
        headers['Authorization'] = 'Bearer ' + token
    limit = float(model['request_timeout_s'])
    text = ''
    async with asyncio.timeout(limit):
        async with client.stream('POST', base + '/chat/completions', json=payload,
                                 headers=headers, timeout=limit) as response:
            response.raise_for_status()
            if response.headers.get('Content-Type', '').split(';', 1)[0] != 'text/event-stream':
                raise ValueError('Expected model SSE response')
            async for raw in response.aiter_lines():
                if not raw.startswith('data:'):
                    continue
                event = raw[5:].strip()
                if event == '[DONE]':
                    break
                choices = json.loads(event).get('choices', [])
                if not choices:
                    continue
                choice = choices[0]
                if choice.get('finish_reason') == 'length':
                    raise ValueError('Token limit reached before the action was complete.')
                text += choice.get('delta', {}).get('content') or ''
                if choice.get('finish_reason') == 'stop':
                    return parse_command(text, dual, hand)
    raise ValueError('The response ended before the action was complete.')


class LiveDemo:
    def __init__(self, config, port):
        self.config = config
        self.embodiment = config['execution'].get('embodiment', 'franka_probe')
        self.dual = self.embodiment == 'dual_x5'
        self.hand = self.embodiment == 'dual_franka_inspire'
        self.environment = X5_ENVIRONMENT if self.dual else ENVIRONMENT
        self.command = 'dual_x5' if self.dual else 'robot_step' if self.hand else 'move'
        self.lock = Lock()
        self.frame = None
        self.rev = 0
        self.goal = ''
        self.status = 'Starting ROSWorld…'
        self.feedback = self.probe_rejection = ''
        self.steps = 0
        self.actions = 0
        self.frame_seq = 0
        self.physics_steps = self.sim_time_s = 0
        self.desktop_samples = 0
        self.desktop_changes = 0
        self.history = deque(maxlen=150)
        self.event_id = 0
        self.cleared_at = 0
        self.reset_requested = False
        self.origin = None
        self.motion_requests = 0
        self.voice_context = []
        self.requests = self.probe_range_retries = 0
        self.jobs = {}
        self.retired = None
        self.slots = asyncio.Semaphore(2)
        self.pending = None
        self.preempt = False
        self.last_latency = None
        self.epoch = monotonic()
        self.plan = None
        self.stream = config['streaming']
        self.gate = AdaptiveFrameGate(**{k: self.stream[k] for k in
                                         ('motion_threshold','interrupt_threshold','heartbeat_s')})
        self.image_turns = config['openai']['image_turns']
        if self.image_turns < 1 or self.stream['video_frames_per_turn'] < 1:
            raise ValueError('Invalid video history window')
        self.video = deque(maxlen=self.stream['video_frames_per_turn'])
        self.observations = deque()
        self.port = port
        self.loop = asyncio.new_event_loop()
        self.client = httpx.AsyncClient(trust_env=False)

    def record(self, kind, text, rev=None):
        self.event_id += 1
        self.history.append({'id': self.event_id, 'kind': kind, 'text': text,
                             'rev': self.rev if rev is None else rev,
                             'time': datetime.now(timezone(timedelta(hours=8))).strftime('%H:%M:%S')})

    def instruct(self, text, *, voice_context=None, preceding=(), clear=False, reset=False):
        with self.lock:
            if self.reset_requested or (self.pending and self.pending[1] == 'reset'):
                return self.rev
            if self.goal and text:
                self.record('system', 'Cancelled the remaining actions for the previous task.')
            if self.goal and not text and not (reset or clear):
                self.record('system', 'Stop requested.')
            self.rev += 1
            self.requests = self.probe_range_retries = 0
            if self.retired:
                self.retired.cancel()
                self.retired = None
            if clear:
                self.cleared_at = self.rev
                self.history.clear()
                self.actions = 0
            self.goal = text
            self.voice_context = voice_context or []
            self.origin = None
            self.motion_requests = 0
            self.observations.clear()
            self.plan = self.last_latency = None
            self.preempt = False
            self.video.clear()
            self.feedback = self.probe_rejection = ''
            self.steps = 0
            for part in preceding:
                self.record('user', part)
            if self.goal:
                self.record('user', self.goal)
            self.status = 'Ready' if clear else ('Instruction received' if self.goal else 'Stopped')
            if reset:
                self.reset_requested = True
                self.status = 'Resetting…'
                self.record('system', 'Resetting the keyboard, mouse and both arms.' if self.dual else ('Resetting the keyboard, mouse and hands.' if self.hand else 'Resetting the keyboard, mouse and probe.'))
            if not self.goal or not self.can_overlap:
                self.cancel_stale(self.rev)
            return self.rev

    async def serve(self, request):
        if not re.fullmatch(r'(?:localhost|127\.0\.0\.1)(?::[0-9]{1,5})?', request.host):
            raise web.HTTPForbidden()
        headers = {'Cache-Control': 'no-store', 'X-Content-Type-Options': 'nosniff'}
        path = request.path
        if path in {'/', '/i18n.js', '/pcm.js', '/voice.js'}:
            name = 'demo.html' if path == '/' else path[1:]
            return web.FileResponse(Path(__file__).with_name(name), headers=headers)
        if path in BRAND_ASSETS:
            return web.FileResponse(BRAND_MEDIA / path[1:], headers=headers)
        if path == '/eye':
            with self.lock:
                frame = self.frame
            if not frame:
                raise web.HTTPServiceUnavailable()
            return web.Response(body=frame, content_type='image/jpeg', headers=headers)
        if path == '/state':
            with self.lock:
                info = dict(resetting=bool(self.reset_requested or (self.pending and self.pending[1] == 'reset')), worker_id=os.getpid(), cleared_at=self.cleared_at, status=self.status, goal=self.goal, actions=self.actions,
                            feedback=self.feedback, history=list(self.history), frame_seq=self.frame_seq,
                            latency_ms=self.last_latency, physics_steps=self.physics_steps, sim_time_s=self.sim_time_s,
                            desktop_samples=self.desktop_samples, desktop_changes=self.desktop_changes,
                            provider=self.config['provider'], embodiment=self.embodiment,
                            control=self.command if self.dual or self.hand else 'eye_relative',
                            capture_views=self.config['observation']['capture_views'],
                            replan_during_motion=self.stream['replan_during_motion'],
                            sample_hz=self.config['observation']['sample_hz'], motion_requests=self.motion_requests,
                            thinking_during_motion=bool(self.pending and self.rev in self.jobs and not self.jobs[self.rev].done()),
                            decision_model=self.config['openai']['decision_model'] if self.cloud else 'local')
            return web.json_response(info, headers=headers)
        if request.headers.get('Origin') != f'http://{request.host}':
            raise web.HTTPForbidden()
        if path == '/frames':
            ws = web.WebSocketResponse(max_msg_size=16, compress=False)
            await ws.prepare(request)
            seq = -1
            try:
                while not ws.closed:
                    with self.lock:
                        frame, current = self.frame, self.frame_seq
                    if not frame or current == seq:
                        await asyncio.sleep(.008)
                        continue
                    seq = current
                    await ws.send_bytes(frame)
                    if (await ws.receive(timeout=10)).data != 'next':
                        break
            except (ConnectionError, asyncio.TimeoutError):
                pass
            finally:
                await ws.close()
            return ws
        if self.reset_requested or (self.pending and self.pending[1] == 'reset'):
            raise web.HTTPConflict(text='Reset in progress. Try again shortly.')
        if path == '/reset':
            self.instruct('', reset=True)
            if self.voice is not None:
                self.voice_task.cancel()
            return web.Response(text='OK')
        if path == '/clear':
            self.instruct('', clear=True)
            if self.voice is not None:
                self.voice_task.cancel()
            return web.json_response({'cleared_at': self.cleared_at}, headers=headers)
        if path == '/instruction':
            if request.content_type != 'application/json':
                raise web.HTTPUnsupportedMediaType()
            try:
                text = (await request.json())['text']
                if not isinstance(text, str):
                    raise ValueError
            except (ValueError, KeyError, TypeError):
                raise web.HTTPBadRequest(text='Invalid instruction.')
            self.instruct(text)
            return web.Response(text='OK')
        if self.cloud is None or self.voice is not None:
            raise web.HTTPConflict(text='Voice is unavailable or already in use.')
        ws = web.WebSocketResponse(max_msg_size=2048, heartbeat=15)
        self.voice = ws
        self.voice_task = asyncio.current_task()
        try:
            await ws.prepare(request)
            await Live(self, ws).run()
        finally:
            self.voice = self.voice_task = None
            await ws.close()
        return ws

    async def start(self):
        self.voice = self.cloud = None
        if self.config['provider'] == 'openai':
            key = read_key(os.getenv('ANYDIVE_KEY_FILE'))
            self.cloud = session(key)
        app = web.Application()
        for path in ('/', '/i18n.js', '/state', '/eye', '/frames', '/voice', '/pcm.js', '/voice.js', *BRAND_ASSETS):
            app.router.add_get(path, self.serve)
        app.router.add_post('/instruction', self.serve)
        app.router.add_post('/clear', self.serve)
        app.router.add_post('/reset', self.serve)
        self.runner = web.AppRunner(app, access_log=None, shutdown_timeout=3)
        await self.runner.setup()
        await web.TCPSite(self.runner, '127.0.0.1', self.port).start()
        self.port = self.runner.addresses[0][1]

    def __enter__(self):
        self.policy_thread = Thread(target=self.loop.run_forever, daemon=True)
        self.policy_thread.start()
        try:
            asyncio.run_coroutine_threadsafe(self.start(), self.loop).result()
        except Exception:
            self.__exit__()
            raise
        print(f'Demo UI: http://127.0.0.1:{self.port}', flush=True)
        return self

    async def shutdown(self):
        if self.voice is not None:
            await self.voice.close()
        if hasattr(self, 'runner'):
            await self.runner.cleanup()
        with self.lock:
            self.cancel_stale(None)
            if self.retired:
                self.retired.cancel()
        if self.cloud is not None:
            await self.cloud.close()
        await self.client.aclose()

    def __exit__(self, *_):
        try:
            asyncio.run_coroutine_threadsafe(self.shutdown(), self.loop).result(timeout=10)
        finally:
            self.loop.call_soon_threadsafe(self.loop.stop)
            self.policy_thread.join()
            self.loop.close()

    async def propose(self, goal, jpeg, feedback, previous=None, observations=()):
        prompt = (HAND_PROMPT.replace('{instruction}', goal) if self.hand else
                  JsonBlockProtocol.system_prompt(self.environment, goal))
        if not self.dual:
            execution = ('A new observation may arrive during a large movement. Use the latest camera grid '
                         'and measured state as the reference for your next action. The controller compensates '
                         'for motion during inference. Keep zero offsets on axes you want to leave unchanged.')
            if self.hand:
                prompt = execution + '\n' + prompt
            else:
                start = prompt.index('## EXECUTION')
                end = prompt.index('## RESPONSE FORMAT', start)
                prompt = prompt[:start] + '## EXECUTION\n\n' + execution + '\n\n' + prompt[end:]
        retire = previous.cancel if previous else None
        try:
            async with self.slots:
                if self.cloud is None:
                    if retire:
                        retire()
                    parsed = await first_command(self.client, self.config['model'], prompt, jpeg, feedback, self.dual, self.hand)
                else:
                    def complete(text):
                        if text.count('```') < 2 or ('<think>' in text and '</think>' not in text):
                            return False
                        try:
                            parse_command(text, self.dual, self.hand)
                            return True
                        except (ValueError, TypeError, KeyError):
                            return False

                    line = await decide(self.cloud, self.config['openai'], prompt, feedback, retire, observations, complete)
                    parsed = parse_command(line, self.dual, self.hand)
                    feedback['answer'] = line
                if self.hand:
                    from robot_protocol import validate_action, model_protocol
                    validate_action(parsed[1], **model_protocol(feedback['state']))
                feedback['ready'] = monotonic()
                return parsed
        finally:
            if retire:
                retire()

    def launch(self, jpeg, feedback):
        previous = None
        if self.retired:
            self.retired.cancel()
        if self.jobs and self.can_overlap:
            _, previous = self.jobs.popitem()
        self.cancel_stale(None)
        self.retired = previous
        history = tuple(self.observations)
        feedback['video'] = tuple(self.video)
        feedback['views'] = ' '.join(self.config['observation']['capture_views']).upper()
        if self.hand:
            feedback['views'] = feedback['views'].replace('PROBE', 'INDEX')
        feedback['start'] = monotonic()
        feedback['moving'] = self.pending is not None
        notes = []
        if self.feedback:
            notes.append(f'Latest completed action result: {self.feedback}')
        if self.probe_rejection:
            notes.append(f'The last proposed move was rejected and not executed: {self.probe_rejection} '
                         'Use the latest observation and propose a smaller move (e.g. at most 7.5 cm total).')
        if feedback['moving']:
            notes.append('A robot action was still in progress at this observation.')
        feedback['event_notes'] = notes
        if feedback['moving']:
            self.motion_requests += 1
        self.plan = feedback
        task = self.propose(self.goal, jpeg, feedback, previous, history)
        self.jobs[self.rev] = asyncio.run_coroutine_threadsafe(task, self.loop)
        self.requests += 1

    @property
    def can_overlap(self):
        options = self.config['interaction']
        return options['overlap_requests'] and options['max_inflight_requests'] >= 2

    def cancel_stale(self, current):
        for version in tuple(self.jobs):
            if version != current:
                self.jobs.pop(version).cancel()

    def stream_frame(self, jpeg, receipt):
        now = monotonic()
        self.video.append((now - self.epoch, jpeg))
        with Image.open(BytesIO(jpeg)) as image:
            image.draft('RGB', (320, 200))
            w, h = image.width // 2, image.height // 2
            frames = [CameraFrame(image=image.crop((x,y,x+w,y+h)))
                      for y in (0,h) for x in (0,w)]
        phase = 'executing' if self.pending else 'idle'
        if receipt:
            phase = 'stopped' if receipt.get('error') else 'reached'
        packet = VideoFramePacket(frames=frames, t_sim=now, done=False, action_phase=phase)
        return self.gate.evaluate(packet)[:2]

    def replan(self, jpeg, state, admit):
        options = self.stream
        if not options['replan_during_motion'] or self.fine:
            return
        job = self.jobs.get(self.rev)
        if job is not None:
            self.preempt = job.done() and not job.cancelled() and job.exception() is None
        elif (admit and monotonic() - self.dispatched >= options['min_replan_interval_s']
              and self.requests < self.config['interaction']['max_requests']
              and self.steps < self.config['interaction']['max_steps']):
            self.launch(jpeg, {'state': state, 'prior_speech': self.voice_context})

    def update(self, jpeg, receipt, *, arm_state=None, physics_steps=0, sim_time_s=0, phase=None, desktop_samples=0, desktop_changes=0):
        with self.lock:
            if self.dual:
                JsonBlockProtocol.check_action(arm_state, ROBODOJO_ACTION_SCHEMA)
            elif not self.hand:
                if self.origin is None:
                    self.origin = arm_state
                arm_state = {'probe': {k: round(100 * (x - base), 3) for k, x, base in
                                       zip(SCHEMA['probe'], arm_state, self.origin, strict=True)}}
            admit, interrupt = self.stream_frame(jpeg, receipt)
            self.frame = jpeg
            self.frame_seq += 1
            self.physics_steps, self.sim_time_s = physics_steps, sim_time_s
            self.latest_state = arm_state
            self.desktop_samples = desktop_samples
            self.desktop_changes = desktop_changes
            rev = self.rev
            if self.pending:
                version, command, _ = self.pending
                if not receipt or receipt['rev'] != version:
                    if command == self.command and version == rev and self.goal:
                        self.replan(jpeg, arm_state, admit)
                    return
                self.preempt = False
                self.pending = None
                if version < self.cleared_at:
                    return
                error = receipt.get('error')
                result = receipt.get('result', '')
                if command == 'reset':
                    self.status = 'Reset failed' if error else 'Reset complete'
                    self.record('error' if error else 'system', error or result, version)
                    return
                if self.dual and not error and result not in ('reached','stopped'):
                    error = 'Unexpected dual-arm receipt.'
                if self.hand and not error and result not in ('executed', 'stopped'):
                    error = 'Unexpected hand receipt.'
                if self.command == 'move' and not error and not re.fullmatch(r'Measured probe displacement: \[[-0-9., ]+\] mm', result):
                    error = 'Paused: missing displacement measurement.'
                self.record('error' if error else 'receipt', error or result, version)
                if version != rev:
                    return
                if error:
                    self.cancel_stale(None)
                    self.goal = ''
                    self.status = error
                    return
                self.actions += 1
                self.feedback = result
                interrupt = False
            if self.reset_requested:
                self.reset_requested = False
                self.pending = (rev, 'reset', ())
                return
            if not self.goal:
                self.status = 'Ready' if self.status == 'Starting ROSWorld…' else self.status
                return
            job = self.jobs.get(rev)
            if self.steps >= self.config['interaction']['max_steps']:
                self.goal = ''
                self.status = 'Action limit reached'
                self.record('system', self.status)
                return
            if job is not None and interrupt:
                self.record('system', 'The screen changed. Reassessing…')
                job = None
            if job is None:
                if self.requests >= self.config['interaction'].get('max_requests',24):
                    self.cancel_stale(None)
                    self.goal = ''
                    self.status = 'Paused because the view keeps changing.'
                    self.record('system', self.status)
                    return
                feedback = {'state': arm_state, 'prior_speech': self.voice_context}
                self.launch(jpeg, feedback)
                self.status = 'Waiting for the model…'
                return
            return self.consume(job, arm_state)

    def poll_result(self):
        if not self.goal:
            return
        job = self.jobs.get(self.rev)
        if job is None or not job.done() or job.cancelled():
            return
        if self.pending:
            if self.pending[0] == self.rev and self.pending[1] == self.command:
                self.preempt = job.exception() is None
            return
        return self.consume(job, self.latest_state)

    def consume(self, job, arm_state):
        rev = self.rev
        if not job.done():
            return
        del self.jobs[rev]
        try:
            command, args = job.result()
        except (ValueError, OSError, KeyError, TypeError, httpx.HTTPError, aiohttp.ClientError) as exc:
            self.plan = None
            if (isinstance(exc, ProbeRangeError)
                    and self.probe_range_retries < MAX_PROBE_RANGE_RETRIES
                    and self.requests < self.config['interaction']['max_requests']):
                self.probe_range_retries += 1
                self.probe_rejection = str(exc)
                self.status = 'Probe move exceeded 8 cm. Replanning…'
                self.record('system', self.status)
                return
            self.goal = ''
            self.status = 'Model request timed out' if isinstance(exc, (TimeoutError, httpx.TimeoutException)) else f'Model error: {exc}'
            self.record('error', self.status)
            return
        self.probe_range_retries = 0
        self.probe_rejection = ''
        plan, self.plan = self.plan, None
        original = {'probe': {k: v/10 for k, v in zip(SCHEMA['probe'], args)}} if command == 'move' else args
        answer = plan.get('answer') or '```json\n' + json.dumps(original) + '\n```'
        distance = self.stream['fine_distance_cm']
        angle = self.stream['fine_angle_rad']
        if self.dual:
            args, corrected = compensate_action_delta(args, plan['state'], arm_state)
            self.fine = is_fine_action(args, fine_distance_cm=distance, fine_angle_rad=angle)
        else:
            corrected = False
            if plan['moving']:
                adjusted = franka_stream.remaining(command, args, plan['state'], arm_state)
                if adjusted is None:
                    self.status = 'Observing the result…'
                    return
                corrected = adjusted != args
                args = adjusted
            self.fine = franka_stream.fine_motion(command, args, arm_state, distance, angle)
        self.observations.append((plan['video'], plan['state'], answer, plan['prior_speech'], plan['event_notes']))
        if len(self.observations) >= self.image_turns:
            video, state, text, prior, notes = self.observations[-self.image_turns]
            self.observations[-self.image_turns] = (tuple((t, None) for t,_ in video), state, text, prior, notes)
        if corrected:
            self.record('system', 'Adjusted the remaining motion to the current pose.')
        self.dispatched = monotonic()
        ready = plan['ready']
        self.last_latency = dict(request=round(1000*(ready-plan['start']), 2),
                                 dispatch=round(1000*(self.dispatched-ready), 2))
        label = f'Move probe: {args} mm' if command == 'move' else json.dumps(args, ensure_ascii=False)
        self.record('model', label)
        self.status = label
        self.steps += 1
        if self.command == 'move' and not any(args):
            self.actions += 1
            return
        self.pending = (rev, command, args)
        return command, args
