"""Run the ROSWorld Eye capture benchmark or interactive browser demo."""

import argparse
from contextlib import nullcontext
from hashlib import blake2s
from io import BytesIO
import json
import math
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory, mkdtemp
import signal
from time import monotonic, sleep
import traceback

from deployment import read_config
from panel import PanelRenderer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('rosworld.yaml'))
    parser.add_argument('--guest-image', type=Path, required=True)
    parser.add_argument('--check', action='store_true', help='Validate deployment without starting a VM or calling a model')
    parser.add_argument('--seconds', type=float)
    parser.add_argument('--demo', action='store_true')
    parser.add_argument('--attach-vm', type=Path, help='Reuse a resident Eye vm_qemu_state.json; leave QEMU running on exit')
    parser.add_argument('--port', type=int, default=8772)
    args = parser.parse_args()
    args.config = args.config.resolve()
    config = read_config(args.config)
    config['config_path'] = args.config
    from deployment import configure, check
    configure(config, args.config.parent)
    if args.check:
        check(config, args.guest_image, args.attach_vm)
        return
    seconds = args.seconds if args.seconds is not None else (config['interaction']['session_timeout_s'] if args.demo else 20)
    obs = config['observation']
    save_images = config.get('audit', {}).get('save_images', False)
    if type(save_images) is not bool:
        parser.error('audit.save_images must be true or false')
    hz = float(obs['sample_hz'])
    if not math.isfinite(hz) or hz <= 0 or not math.isfinite(seconds) or seconds <= 0:
        parser.error('sample_hz and seconds must be positive')
    if not 0 <= obs['publish_phase'] < 1 or not isinstance(obs['render_passes'], int) or obs['render_passes'] < 1:
        parser.error('Invalid publish phase or render pass count')
    if not 1 <= obs['texture_quality'] <= 100 or config['runtime']['motion_slice_ms'] <= 0:
        parser.error('Invalid texture quality or motion slice')
    from quad_view import VIEWS
    if config['execution'].get('embodiment') == 'dual_x5':
        from x5_spec import ROBODOJO_CAMERAS
        VIEWS = ('eye', *ROBODOJO_CAMERAS)
    if tuple(obs['capture_views']) != VIEWS or config['runtime']['backend'] != 'local':
        parser.error('This check requires the local four-camera configuration')
    if config['provider'] not in {'openai', 'local'}:
        parser.error('Unknown provider')
    if args.demo and config['provider'] == 'openai':
        from terra import read_key, api_base
        api_base()
        read_key(os.getenv('ANYDIVE_KEY_FILE'))
    if args.demo and config['provider'] == 'local' and not all(os.environ.get(config['model'][key]) for key in ('base_url_env', 'model_id_env')):
        parser.error('Set the model base URL and model ID environment variables from rosworld.yaml')
    if not args.guest_image.is_file():
        parser.error(f'Guest image not found: {args.guest_image}')
    sys.path.insert(0, str(config['paths']['rosworld_root'] / 'PeripheralSim'))

    def terminate(*_):
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, terminate)
    with TemporaryDirectory(prefix='anydive-eye-', dir='/dev/shm') as scratch:
        run_simulation(args, config, seconds, hz, save_images, Path(scratch))


def free_keyboard(asset, output):
    from pxr import Usd, UsdPhysics, PhysxSchema
    stage = Usd.Stage.CreateNew(str(output))
    root = stage.DefinePrim('/Keyboard', 'Xform')
    root.GetReferences().AddReference(asset['usd_path'], '/Keyboard')
    stage.SetDefaultPrim(root)
    mount = stage.GetPrimAtPath('/Keyboard/Joints/BaseMount')
    base = stage.GetPrimAtPath('/Keyboard/Base')
    UsdPhysics.FixedJoint(mount).CreateJointEnabledAttr(False)
    mount.RemoveAPI(UsdPhysics.ArticulationRootAPI)
    mount.RemoveAPI(PhysxSchema.PhysxArticulationAPI)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    articulation = PhysxSchema.PhysxArticulationAPI.Apply(base)
    articulation.CreateEnabledSelfCollisionsAttr(False)
    articulation.CreateSolverPositionIterationCountAttr(16)
    articulation.CreateSolverVelocityIterationCountAttr(4)
    stage.GetRootLayer().Save()
    asset['usd_path'] = str(output)


def run_simulation(args, config, seconds, hz, save_images, scratch):
    from capture import DesktopCapture

    socket_path = scratch / 'qemu-vnc.sock'
    from qemu_guest import Guest
    from vm_bridge import VMBridge

    runs = Path(config['paths']['runs_dir'])
    runs.mkdir(parents=True, exist_ok=True)
    run = Path(mkdtemp(prefix='eye-demo-' if args.demo else 'eye-sync-', dir=runs))
    print(f'Run: {run}', flush=True)
    runtime = config['runtime']
    guest = None
    try:
        if args.attach_vm:
            state = json.loads(args.attach_vm.read_text())
            cmd = Path(f"/proc/{int(state['pid'])}/cmdline").read_bytes().decode().split('\0')
            if state['kind'] != 'qemu' or 'qemu-system' not in cmd[0] or not any(state['boot_image'] in x for x in cmd):
                raise RuntimeError('Guest state does not match the resident QEMU process')
            address = cmd[cmd.index('-vnc')+1]
            if not address.startswith('unix:/dev/shm/anydive-eye-'):
                raise RuntimeError('Expected a private Eye socket')
            socket_path = Path(address[5:])
            ports = {int(k):v for k,v in state['ports'].items()}
            guest_bridge = VMBridge(f'http://127.0.0.1:{ports[5000]}', episode_id=run.name)
        else:
            guest = Guest(run, args.guest_image, socket_path)
            guest.start()
            ports = guest.ports
            guest_bridge = VMBridge(guest.url, episode_id=run.name)
            guest_bridge.execute(f"import subprocess; subprocess.run(['xrandr', '-s', {runtime['display_mode']!r}], check=True)")
            if runtime['desktop'] == 'openbox':
                from desktop import install
                install(guest_bridge, runtime['packages'])
                guest_bridge.execute(Path(__file__).with_name('guest_desktop.py').read_text(), timeout_s=90)
                from desktop import start_dock
                guest_bridge.execute(start_dock(), timeout_s=30)
            elif runtime['desktop'] == 'gnome':
                guest_bridge.execute("import subprocess as sp; sp.run(['systemctl','--user','set-environment',"
                                     "'GALLIUM_DRIVER=softpipe','LIBGL_ALWAYS_SOFTWARE=1'],check=True)")
            else:
                raise ValueError('Unknown runtime.desktop')
            guest_bridge.execute("""import subprocess as sp
for name, value in [('use-default-font', 'false'), ('editor-font', 'Monospace 30')]:
    sp.run(['gsettings','set','org.gnome.gedit.preferences.editor',name,value],check=True)
""")
            if runtime.get('cursor_radius_px', 0):
                from desktop import start_cursor
                guest_bridge.execute(start_cursor(runtime['cursor_radius_px']), timeout_s=30)
        guest_bridge.execute("""import subprocess as sp
if 'DPMS is Enabled' in sp.check_output(['xset', 'q'], text=True):
    sp.run(['xset', 'dpms', 'force', 'on'], check=True)
    sp.run(['xset', '-dpms'], check=True)
sp.run(['xset', 's', 'reset'], check=True)
sp.run(['xset', 's', 'off'], check=True)
sp.run(['xset', 'm', '1/1', '0'], check=True)
sp.run(['xset', 'r', 'off'], check=True)
""")
        bridge = guest_bridge if args.demo else None
        if bridge is not None:
            bridge.install_mouse_backend()
        print("READY guest desktop", flush=True)
        from peripheral_reset import reset
        dual = config['execution'].get('embodiment') == 'dual_x5'
        if dual:
            from x5 import prepare
            backend = prepare(config)
        from isaacsim import SimulationApp

        seed = os.environ.get('ROSWORLD_SHADER_CACHE')
        if seed:
            import shutil
            for name in ('nv_shadercache', 'shadercache'):
                src = Path(seed)/name
                if src.is_dir():
                    shutil.copytree(src, run/'kit/cache'/name)
        app = SimulationApp({'headless': True, 'multi_gpu': False,
                             'anti_aliasing': runtime['anti_aliasing'],
                             'active_gpu': config['runtime']['gpu_index'],
                             'physics_gpu': config['runtime']['gpu_index'],
                             'limit_cpu_threads': config['runtime']['isaac_cpu_threads'],
                             'fast_shutdown': True,
                             'extra_args': ['--portable-root', str(run / 'kit')]})
        try:
            from robot_env import RobotEnvironment
            from deployment import load_scene
            profile = load_scene(config)
            keyboard = profile['assets']['keyboard']
            if keyboard.get('movable'):
                free_keyboard(keyboard, run / 'keyboard.usda')
            if not profile['scene']['top_camera']['enabled']:
                raise ValueError('Four-camera capture requires Top')
            camera = profile['scene']['eye_camera']
            width, height = camera['resolution']
            max_width = config['observation']['views']['eye']['max_width_px']
            if width > max_width:
                camera['resolution'] = [max_width, round(height * max_width / width)]
            profile['scene']['top_camera']['resolution'] = camera['resolution'].copy()
            # Preserve the resolved device and scene settings used by this run.
            import yaml
            (run / 'effective_profile.yaml').write_text(yaml.safe_dump(profile, sort_keys=False))
            if dual:
                from x5_desk import Desk
                env = Desk(app, run/'simulation', bridge=None, episode_id=run.name, config=profile, backend=backend)
            else:
                environment = RobotEnvironment
                if profile['robot']['backend'] == 'dual_franka':
                    from hand import HandMotion

                    class HandEnvironment(HandMotion, RobotEnvironment):
                        pass

                    environment = HandEnvironment
                env = environment(app, run / 'simulation', bridge=bridge, episode_id=run.name, config=profile)
            try:
                from quad_view import QuadView
                env.camera.pause()
                env.screen_camera.pause()
                if dual:
                    from x5_view import X5View
                    grid = X5View(env, backend[0])
                    env.dual.verify()
                else:
                    grid = QuadView(env, config['observation']['views'])
                def connect_input():
                    if bridge is not None:
                        if args.attach_vm:
                            import socket
                            print('READY attached scene; waiting for demo port handoff', flush=True)
                            deadline = monotonic() + 600
                            while monotonic() < deadline:
                                with socket.socket() as test:
                                    if test.connect_ex(('127.0.0.1',args.port)) != 0:
                                        break
                                sleep(.5)
                            else:
                                raise TimeoutError('Demo port still occupied')
                        from input_channel import connect
                        connect(bridge, ports[8080])
                        env.bridge = bridge

                print("READY Isaac Sim scene and four cameras initialized", flush=True)
                if args.demo:
                    from simulator import LiveDemo
                demo_context = LiveDemo(config, args.port) if args.demo else nullcontext()
                with demo_context as demo, DesktopCapture(socket_path, config['runtime']['capture_timeout_s'], config['observation']['texture_quality'],
                                                                   refresh_session=runtime['refresh_vnc_session']) as capture:
                    measure(env, grid, capture.screenshot, config['observation'], seconds, hz, run,
                            save_images=save_images, demo=demo, connect_input=connect_input)
            finally:
                env.close()
        except Exception:
            traceback.print_exc()
            raise
        finally:
            try:
                if guest is not None:
                    guest.close()
            finally:
                app.close(wait_for_replicator=False, skip_cleanup=True)
    finally:
        if guest is not None:
            guest.close()


def measure(env, grid, screenshot, observation, seconds, hz, run, *, save_images, demo, connect_input):
    from PIL import Image

    deadline = monotonic() + observation['startup_timeout_s']
    while True:
        try:
            initial = screenshot()
            with Image.open(BytesIO(initial)) as desktop:
                lo, hi = desktop.convert('L').getextrema()
                if hi - lo < 16:
                    raise RuntimeError('Guest desktop is blank; waiting for its first visible window')
            break
        except (OSError, RuntimeError):
            if monotonic() >= deadline:
                raise
            sleep(0.5)
    panel = PanelRenderer(grid, initial)
    view = observation['views']['eye']
    eye_ready_deadline = monotonic() + observation['startup_timeout_s']
    for _ in range(8):
        env.world.render()
    while monotonic() < eye_ready_deadline:
        env.world.render()
        first_eye = grid.image(panel)
        if first_eye is not None:
            if save_images:
                first_eye.save(run / 'eye-warmup.jpg', quality=view['jpeg_quality'])
            break
    else:
        raise RuntimeError('Startup failed: Four cameras did not produce a valid frame after applying the desktop texture')
    connect_input()
    if demo is not None:
        warm = BytesIO()
        first_eye.save(warm, format='JPEG', quality=view['jpeg_quality'])
        demo.update(warm.getvalue(), env, desktop_samples=1, desktop_changes=0,
                    physics_steps=env.step_index, sim_time_s=env.world.current_time - env.sim_start)
    print(f'READY first valid four-view frame; beginning {hz:g} Hz measurement', flush=True)

    period = 1 / hz

    def service_until(deadline):
        if demo is None:
            sleep(max(0, deadline - monotonic()))
            return
        while (remaining := deadline - monotonic()) > 0:
            ahead = (env.world.current_time - sim_start) - (monotonic() - start)
            if ahead > 0:
                sleep(min(remaining, ahead))
            elif demo.motion is None:
                env.advance(env.physics_dt)
                if demo.polling and monotonic() >= demo.next_poll:
                    if hasattr(env, 'dual'):
                        env.dual.slice_deadline = deadline
                    demo.service_motion(env)
            else:
                if hasattr(env, 'dual'):
                    env.dual.slice_deadline = deadline
                elif remaining < demo.config['runtime']['motion_slice_ms']/1000:
                    sleep(remaining)
                    return
                demo.service_motion(env)

    count = 0
    missed = 0
    refreshed = int(demo is not None)
    changed = 0
    last_desktop = blake2s(initial).digest()
    timings = []
    latest_eye = None
    published_step = env.step_index if demo is not None else None
    sim_start = env.world.current_time
    start = monotonic()
    for seq in range(math.ceil(seconds * hz)):
        tick = start + (seq + int(demo is not None)) * period
        service_until(tick)
        if demo is not None and published_step == env.step_index:
            service_until(monotonic() + env.physics_dt)
        if monotonic() - tick >= period or (demo is not None and published_step == env.step_index):
            missed += 1
            continue
        captured = monotonic()
        try:
            data = screenshot()
        except (OSError, RuntimeError) as exc:
            print(f'Capture failed: {exc}', flush=True)
            missed += 1
            continue
        received = monotonic()
        signature = blake2s(data).digest()
        stage_ms = None
        desktop_changed = False
        refreshed += 1
        if signature != last_desktop:
            stage_started = monotonic()
            panel.refresh(data)
            stage_ms = (monotonic() - stage_started) * 1000
            last_desktop = signature
            desktop_changed = True
            changed += 1
        grid.sync_probe()
        for _ in range(observation['render_passes'] if desktop_changed else 2):
            env.world.render()
        image = grid.image(panel)
        if image is None:
            missed += 1
            continue
        jpeg = BytesIO()
        image.save(jpeg, format='JPEG', quality=view['jpeg_quality'])
        latest_eye = jpeg.getvalue()
        if demo is None:
            sleep(max(0, tick + period * observation['publish_phase'] - monotonic()))
        count += 1
        finished = monotonic()
        timings.append({'seq': seq, 'capture_ms': None if received is None else (received - captured) * 1000,
                        'texture_stage_ms': stage_ms,
                        'desktop_changed': desktop_changed,
                        'after_capture_ms': None if received is None else (finished - received) * 1000,
                        'output_s': finished - start})
        if demo is not None:
            if hasattr(env, 'dual'):
                env.dual.slice_deadline = tick + period
            published_step = env.step_index
            demo.update(latest_eye, env, desktop_samples=refreshed, desktop_changes=changed,
                        physics_steps=env.step_index, sim_time_s=env.world.current_time - env.sim_start)
    elapsed = max(seconds, monotonic() - start)
    if save_images and latest_eye is not None:
        (run / 'latest-eye.jpg').write_bytes(latest_eye)
    (run / 'frames.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in timings))
    summary = {'target_hz': hz, 'frames': count, 'missed_ticks': missed,
               'elapsed_s': elapsed, 'output_hz': count / elapsed,
               'desktop_samples': refreshed, 'desktop_sample_hz': refreshed / elapsed,
               'desktop_texture_changes': changed}
    (run / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(summary, flush=True)
    if not count or not refreshed:
        raise RuntimeError('No Eye frames or fresh desktop captures were produced')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        sys.exit(130)
