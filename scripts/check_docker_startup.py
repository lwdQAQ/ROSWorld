"""Offline concurrent VM-launch checks with real file locks, no Docker/VM/API calls."""

import multiprocessing as mp
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "OSWorld"))
from desktop_env.providers.docker.provider import DockerProvider


def launch(index, directory, ports, starts, barrier, results):
    try:
        provider = DockerProvider.__new__(DockerProvider)
        provider.lock_file = Path(directory) / "allocation.lock"
        provider.container = None
        provider.environment = {}

        def used():
            scans[0] += 1
            return set(ports.keys())

        def run(*args, **kwargs):
            # The first allocation deliberately exceeds the old 10s deadline.
            time.sleep(10.3 if not starts else 0.05)
            selected = list(kwargs["ports"].values())
            if len(set(selected)) != 4 or any(p in ports for p in selected):
                raise AssertionError("Duplicate host ports")
            for port in selected:
                ports[port] = index
            starts.append(index)
            return SimpleNamespace()

        def ready():
            # All launches must enter Docker before readiness can complete.
            # This would deadlock if readiness still held the allocation lock.
            deadline = time.monotonic() + 5
            while len(starts) != 4:
                if time.monotonic() >= deadline:
                    raise AssertionError("Readiness blocks another allocation")
                time.sleep(0.02)

        scans = [0]
        provider._get_used_ports = used
        provider._wait_for_vm_ready = ready
        provider.client = SimpleNamespace(containers=SimpleNamespace(run=run))
        barrier.wait(timeout=10)
        provider.start_emulator("/unused/image.qcow2", True, "Ubuntu")
        results.put((index, scans[0], None))
    except BaseException as error:
        results.put((index, None, repr(error)))


class DockerStartupChecks(unittest.TestCase):
    def test_four_concurrent_launches_wait_and_get_unique_ports(self):
        context = mp.get_context("spawn")
        with tempfile.TemporaryDirectory() as directory, context.Manager() as manager:
            ports, starts = manager.dict(), manager.list()
            barrier, results = context.Barrier(4), context.Queue()
            processes = [context.Process(target=launch, args=(i, directory, ports, starts, barrier, results)) for i in range(4)]
            try:
                for process in processes:
                    process.start()
                outcomes = [results.get(timeout=30) for _ in processes]
                for process in processes:
                    process.join(timeout=5)
                    self.assertEqual(process.exitcode, 0)
                self.assertEqual(len(ports), 16)
                self.assertTrue(all(scans == 1 and error is None for _, scans, error in outcomes), outcomes)
            finally:
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)

    def test_overlapping_ranges_reserve_distinct_ports(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = DockerProvider.__new__(DockerProvider)
            provider.lock_file = Path(directory) / "allocation.lock"
            provider.container = None
            provider.environment = {}
            # VNC's first free port is also VLC's preferred port.
            provider._get_used_ports = lambda: set(range(8006, 8080))
            provider._wait_for_vm_ready = lambda: None
            recorded = []
            def run(*args, **kwargs):
                recorded.extend(kwargs["ports"].values())
                return SimpleNamespace()
            provider.client = SimpleNamespace(containers=SimpleNamespace(run=run))
            provider.start_emulator("/unused/image.qcow2", True, "Ubuntu")
            self.assertEqual(provider.vnc_port, 8080)
            self.assertEqual(provider.vlc_port, 8081)
            self.assertEqual(len(set(recorded)), 4)

    def test_failed_creation_releases_lock_without_replay(self):
        from filelock import FileLock
        with tempfile.TemporaryDirectory() as directory:
            provider = DockerProvider.__new__(DockerProvider)
            provider.lock_file = Path(directory) / "allocation.lock"
            provider.container = None
            provider.environment = {}
            provider._get_used_ports = lambda: set()
            provider.client = SimpleNamespace(containers=SimpleNamespace(run=lambda: None))
            with patch.object(provider.client.containers, "run", side_effect=RuntimeError("creation failed")) as run:
                with self.assertRaisesRegex(RuntimeError, "creation failed"):
                    provider.start_emulator("/unused/image.qcow2", True, "Ubuntu")
                self.assertEqual(run.call_count, 1)
            with FileLock(str(provider.lock_file), timeout=0):
                pass


if __name__ == "__main__":
    unittest.main(verbosity=2)
