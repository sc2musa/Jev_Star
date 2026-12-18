"""SC2 startup must terminate promptly if its own client exits and serialize Windows cold starts."""

import asyncio
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import AsyncMock, Mock, patch

from sc2_rl_agent.starcraftenv_test.utils import run_logging, sc2_runtime as runtime


def _make_windowed_process(
    install_root,
    lock_dir,
    *,
    timeout=2.0,
    ping_timeout=1.0,
    event_sink=None,
):
    proc = object.__new__(runtime.WindowedSC2Process)
    proc._install_root = install_root
    proc._startup_lock_dir = lock_dir
    proc._startup_lock_timeout = timeout
    proc._startup_ping_timeout = ping_timeout
    proc._event_sink = event_sink
    proc._close_connection = AsyncMock()
    proc._clean = Mock()
    return proc


def _terminate_and_read_stderr(child) -> str:
    try:
        child.kill()
        _, err = child.communicate(timeout=5)
        return err or ""
    except Exception:
        return ""


class StartupTests(unittest.IsolatedAsyncioTestCase):
    async def test_dead_client_cancels_connection_without_waiting_for_socket_timeout(self):
        process = object.__new__(runtime.WindowedSC2Process)
        process._process = Mock()
        process._process.poll.return_value = 1
        with patch.object(runtime.SC2Process, '_connect', new_callable=AsyncMock):
            with self.assertRaisesRegex(RuntimeError, 'exited during startup'):
                await asyncio.wait_for(process._connect(), timeout=.2)

    async def test_successful_connection_is_returned(self):
        process = object.__new__(runtime.WindowedSC2Process)
        process._process = Mock()
        process._process.poll.return_value = None
        websocket = object()
        with patch.object(runtime.SC2Process, '_connect', new_callable=AsyncMock, return_value=websocket):
            self.assertIs(await process._connect(), websocket)

    async def test_concurrent_startups_on_same_root_are_serialized_until_connected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()
            order = []
            first_started = asyncio.Event()
            release_first = asyncio.Event()

            async def fake_aenter(proc):
                name = proc._test_name
                order.append(f"{name}:enter")
                if name == "first":
                    first_started.set()
                    await release_first.wait()
                else:
                    await asyncio.sleep(0.01)
                order.append(f"{name}:ready")
                return name

            p1 = object.__new__(runtime.WindowedSC2Process)
            p1._test_name = "first"
            p1._install_root = root
            p1._startup_lock_dir = lock_dir
            p1._startup_lock_timeout = 2.0

            p2 = object.__new__(runtime.WindowedSC2Process)
            p2._test_name = "second"
            p2._install_root = root
            p2._startup_lock_dir = lock_dir
            p2._startup_lock_timeout = 2.0

            with patch.object(runtime.SC2Process, "__aenter__", new=fake_aenter):
                t1 = asyncio.create_task(p1.__aenter__())
                await first_started.wait()
                t2 = asyncio.create_task(p2.__aenter__())
                await asyncio.sleep(0.15)
                self.assertEqual(order, ["first:enter"])
                release_first.set()
                r1, r2 = await asyncio.gather(t1, t2)

            self.assertEqual((r1, r2), ("first", "second"))
            self.assertEqual(order, ["first:enter", "first:ready", "second:enter", "second:ready"])

    async def test_concurrent_startups_on_different_roots_do_not_block_each_other(self):
        with tempfile.TemporaryDirectory() as tmp:
            root_a = Path(tmp) / "SC2_A"
            root_b = Path(tmp) / "SC2_B"
            lock_dir = Path(tmp) / "locks"
            root_a.mkdir()
            root_b.mkdir()
            both_inside = asyncio.Event()
            inside = 0

            async def fake_aenter(proc):
                nonlocal inside
                inside += 1
                if inside == 2:
                    both_inside.set()
                await asyncio.wait_for(both_inside.wait(), timeout=1.0)
                return proc._install_root.name

            p1 = object.__new__(runtime.WindowedSC2Process)
            p1._install_root = root_a
            p1._startup_lock_dir = lock_dir
            p1._startup_lock_timeout = 2.0

            p2 = object.__new__(runtime.WindowedSC2Process)
            p2._install_root = root_b
            p2._startup_lock_dir = lock_dir
            p2._startup_lock_timeout = 2.0

            with patch.object(runtime.SC2Process, "__aenter__", new=fake_aenter):
                results = await asyncio.gather(p1.__aenter__(), p2.__aenter__())

            self.assertEqual(results, ["SC2_A", "SC2_B"])

    async def test_startup_lock_is_enforced_across_processes_and_released_on_exit(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()
            macro_dir = str(Path(__file__).resolve().parents[1])
            holder_code = (
                "import asyncio, sys\n"
                "from sc2_rl_agent.starcraftenv_test.utils import sc2_runtime as rt\n"
                "async def main():\n"
                "    async with rt.sc2_startup_lock(sys.argv[1], lock_dir=sys.argv[2], timeout=5.0):\n"
                "        print('LOCKED', flush=True)\n"
                "        sys.stdin.readline()\n"
                "asyncio.run(main())\n"
            )
            env = {**os.environ, "PYTHONPATH": macro_dir}
            child = subprocess.Popen(
                [sys.executable, "-c", holder_code, str(root), str(lock_dir)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
            )
            try:
                line = await asyncio.wait_for(asyncio.to_thread(child.stdout.readline), timeout=10.0)
                if line.strip() != "LOCKED":
                    self.fail(f"unexpected child stdout {line!r}; stderr: {_terminate_and_read_stderr(child)}")
                events = []
                with self.assertRaises(TimeoutError):
                    async with runtime.sc2_startup_lock(
                        root,
                        timeout=0.15,
                        poll_interval=0.02,
                        lock_dir=lock_dir,
                        event_sink=lambda kind, **kw: events.append((kind, kw)),
                    ):
                        pass
                self.assertTrue(any(kind == "sc2_startup_lock_waiting" for kind, _ in events))
            finally:
                if child.stdin:
                    try:
                        child.stdin.write("release\n")
                        child.stdin.flush()
                    except OSError:
                        pass
                    child.stdin.close()
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.kill()
                    child.wait(timeout=5)
                if child.stdout:
                    child.stdout.close()
                if child.stderr:
                    child.stderr.close()

            async with runtime.sc2_startup_lock(root, timeout=1.0, poll_interval=0.02, lock_dir=lock_dir):
                pass

    async def test_cross_process_lock_survives_different_temp_dirs_and_hard_kill(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            child_temp = Path(tmp) / "child_temp"
            parent_temp = Path(tmp) / "parent_temp"
            shared_local = Path(tmp) / "shared_local"
            for d in (root, child_temp, parent_temp, shared_local):
                d.mkdir()
            macro_dir = str(Path(__file__).resolve().parents[1])
            holder_code = (
                "import asyncio, sys\n"
                "from sc2_rl_agent.starcraftenv_test.utils import sc2_runtime as rt\n"
                "async def main():\n"
                "    async with rt.sc2_startup_lock(sys.argv[1], timeout=5.0):\n"
                "        print('LOCKED', flush=True)\n"
                "        sys.stdin.readline()\n"
                "asyncio.run(main())\n"
            )
            child_env = {
                **os.environ,
                "PYTHONPATH": macro_dir,
                "TEMP": str(child_temp),
                "TMP": str(child_temp),
                "TMPDIR": str(child_temp),
                "LOCALAPPDATA": str(shared_local),
                "XDG_CACHE_HOME": str(shared_local),
            }
            parent_env = {
                "TEMP": str(parent_temp),
                "TMP": str(parent_temp),
                "TMPDIR": str(parent_temp),
                "LOCALAPPDATA": str(shared_local),
                "XDG_CACHE_HOME": str(shared_local),
            }
            child = subprocess.Popen(
                [sys.executable, "-c", holder_code, str(root)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=child_env,
            )
            try:
                line = await asyncio.wait_for(asyncio.to_thread(child.stdout.readline), timeout=10.0)
                if line.strip() != "LOCKED":
                    self.fail(f"unexpected child stdout {line!r}; stderr: {_terminate_and_read_stderr(child)}")
                with patch.dict(os.environ, parent_env):
                    with self.assertRaises(TimeoutError):
                        async with runtime.sc2_startup_lock(root, timeout=0.15, poll_interval=0.02):
                            pass
                child.kill()
                child.wait(timeout=5)
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait(timeout=5)
                for stream in (child.stdin, child.stdout, child.stderr):
                    if stream:
                        stream.close()

            with patch.dict(os.environ, parent_env):
                async with runtime.sc2_startup_lock(root, timeout=1.0, poll_interval=0.02):
                    pass

    async def test_lock_is_held_through_api_ping_and_cleans_up_on_ping_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()
            ping_started = asyncio.Event()
            release_ping = asyncio.Event()
            order = []

            class FakeController:
                def __init__(self, name):
                    self.name = name

                async def ping(self):
                    order.append(f"{self.name}:ping_start")
                    if self.name == "first":
                        ping_started.set()
                        await release_ping.wait()
                    order.append(f"{self.name}:ping_done")

            async def fake_aenter(proc):
                order.append(f"{proc._test_name}:connected")
                return FakeController(proc._test_name)

            p1 = _make_windowed_process(root, lock_dir)
            p1._test_name = "first"
            p2 = _make_windowed_process(root, lock_dir)
            p2._test_name = "second"

            with patch.object(runtime.SC2Process, "__aenter__", new=fake_aenter):
                t1 = asyncio.create_task(p1.__aenter__())
                await ping_started.wait()
                t2 = asyncio.create_task(p2.__aenter__())
                await asyncio.sleep(0.15)
                self.assertEqual(order, ["first:connected", "first:ping_start"])
                release_ping.set()
                await asyncio.gather(t1, t2)

            self.assertEqual(
                order,
                ["first:connected", "first:ping_start", "first:ping_done",
                 "second:connected", "second:ping_start", "second:ping_done"],
            )

            class HangingController:
                async def ping(self):
                    await asyncio.sleep(10)

            p_timeout = _make_windowed_process(root, lock_dir, ping_timeout=0.05)
            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock,
                              return_value=HangingController()):
                with self.assertRaisesRegex(TimeoutError, "readiness ping exceeded"):
                    await p_timeout.__aenter__()
            p_timeout._close_connection.assert_awaited()
            p_timeout._clean.assert_called_once()

            async with runtime.sc2_startup_lock(root, timeout=0.2, poll_interval=0.02, lock_dir=lock_dir):
                pass

    async def test_failing_event_sink_does_not_leak_lock_or_mask_startup_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            marker = root / "SC2Data" / "data" / "CASCRepair.mrk"
            marker.parent.mkdir(parents=True)
            marker.write_bytes(b"\x01")

            def broken_sink(kind, **kw):
                raise RuntimeError(f"log sink broken on {kind}")

            p_ok = _make_windowed_process(root, lock_dir, event_sink=broken_sink)
            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock, return_value="controller"):
                self.assertEqual(await p_ok.__aenter__(), "controller")

            p_ok._clean.assert_not_called()
            async with runtime.sc2_startup_lock(root, timeout=0.2, poll_interval=0.02, lock_dir=lock_dir):
                pass

            p_fail = _make_windowed_process(root, lock_dir, event_sink=broken_sink)
            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock,
                              side_effect=RuntimeError("original startup failure")):
                with self.assertRaisesRegex(RuntimeError, r"original startup failure.*CASCRepair\.mrk"):
                    await p_fail.__aenter__()

    async def test_real_constructor_cleans_temp_dir_when_lock_wait_times_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()
            proc = runtime.WindowedSC2Process(
                install_root=root,
                startup_lock_dir=lock_dir,
                startup_lock_timeout=0.05,
            )
            tmp_dir = Path(proc._tmp_dir)
            self.assertTrue(tmp_dir.is_dir())
            async with runtime.sc2_startup_lock(root, timeout=1.0, poll_interval=0.02, lock_dir=lock_dir):
                with self.assertRaises(TimeoutError):
                    await proc.__aenter__()
            self.assertFalse(tmp_dir.exists())
            self.assertIsNone(proc._port)

    async def test_non_finite_timeouts_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()
            for bad in (math.nan, math.inf, -math.inf, -1.0):
                with self.assertRaises(ValueError):
                    async with runtime.sc2_startup_lock(root, timeout=bad, lock_dir=lock_dir):
                        pass
            for bad_env in ("nan", "inf", "-5", "abc"):
                with patch.dict(os.environ, {runtime._STARTUP_LOCK_TIMEOUT_ENV: bad_env}):
                    self.assertEqual(runtime._default_startup_lock_timeout(), runtime.DEFAULT_STARTUP_LOCK_TIMEOUT)

    async def test_startup_failure_and_cancellation_release_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            root.mkdir()

            p_fail = object.__new__(runtime.WindowedSC2Process)
            p_fail._install_root = root
            p_fail._startup_lock_dir = lock_dir
            p_fail._startup_lock_timeout = 1.0

            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock,
                              side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    await p_fail.__aenter__()

            async with runtime.sc2_startup_lock(root, timeout=0.2, poll_interval=0.02, lock_dir=lock_dir):
                pass

            entered = asyncio.Event()

            async def hang(_proc):
                entered.set()
                await asyncio.sleep(10)

            p_cancel = object.__new__(runtime.WindowedSC2Process)
            p_cancel._install_root = root
            p_cancel._startup_lock_dir = lock_dir
            p_cancel._startup_lock_timeout = 1.0

            with patch.object(runtime.SC2Process, "__aenter__", new=hang):
                task = asyncio.create_task(p_cancel.__aenter__())
                await entered.wait()
                task.cancel()
                with self.assertRaises(asyncio.CancelledError):
                    await task

            async with runtime.sc2_startup_lock(root, timeout=0.2, poll_interval=0.02, lock_dir=lock_dir):
                pass

    async def test_casc_repair_marker_is_reported_and_never_deleted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            lock_dir = Path(tmp) / "locks"
            marker = root / "SC2Data" / "data" / "CASCRepair.mrk"
            marker.parent.mkdir(parents=True)
            marker.write_bytes(b"\x01")
            events = []

            p_ok = object.__new__(runtime.WindowedSC2Process)
            p_ok._install_root = root
            p_ok._startup_lock_dir = lock_dir
            p_ok._startup_lock_timeout = 1.0
            p_ok._event_sink = lambda kind, **kw: events.append((kind, kw))

            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock, return_value="controller"):
                self.assertEqual(await p_ok.__aenter__(), "controller")

            self.assertTrue(marker.is_file())
            self.assertEqual(marker.read_bytes(), b"\x01")
            before_events = [kw for kind, kw in events if kind == "sc2_casc_repair_marker"]
            self.assertEqual(len(before_events), 1)
            self.assertEqual(before_events[0]["phase"], "before_launch")
            self.assertEqual(before_events[0]["size"], 1)

            events.clear()
            with patch.object(runtime.SC2Process, "__aenter__", new_callable=AsyncMock,
                              side_effect=RuntimeError("SC2 exited during startup")):
                with self.assertRaisesRegex(RuntimeError, r"SC2 exited during startup.*CASCRepair\.mrk"):
                    await p_ok.__aenter__()

            self.assertTrue(marker.is_file())
            phases = [kw["phase"] for kind, kw in events if kind == "sc2_casc_repair_marker"]
            self.assertEqual(phases, ["before_launch", "after_failure"])


class FactoryTests(unittest.TestCase):
    def test_game_failure_restores_process_factory(self):
        original = runtime.sc2_main.SC2Process
        with patch.object(runtime.os, 'name', 'nt'):
            with patch.object(runtime.sc2_main, 'run_game', side_effect=RuntimeError('test launch failure')):
                with self.assertRaisesRegex(RuntimeError, 'test launch failure'):
                    runtime.run_windowed_game()
        self.assertIs(runtime.sc2_main.SC2Process, original)

    def test_lock_path_normalizes_root_case_and_separators(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "StarCraft II"
            root.mkdir()
            lock_dir = Path(tmp) / "locks"
            p1 = runtime._startup_lock_path(str(root), lock_dir=lock_dir)
            variant = str(root).upper() + os.sep if os.name == "nt" else str(root) + os.sep
            p2 = runtime._startup_lock_path(variant, lock_dir=lock_dir)
            self.assertEqual(p1, p2)

    def test_run_windowed_game_strips_startup_lock_kwargs(self):
        captured = {}

        def fake_run_game(*args, **kwargs):
            captured["kwargs"] = kwargs
            captured["factory"] = runtime.sc2_main.SC2Process
            return "ok"

        with patch.object(runtime.os, "name", "nt"):
            with patch.object(runtime.sc2_main, "run_game", side_effect=fake_run_game):
                res = runtime.run_windowed_game(
                    realtime=False,
                    serialize_startup=False,
                    startup_lock_timeout=42.0,
                )

        self.assertEqual(res, "ok")
        self.assertEqual(captured["kwargs"], {"realtime": False})
        self.assertEqual(captured["factory"].keywords["serialize_startup"], False)
        self.assertEqual(captured["factory"].keywords["startup_lock_timeout"], 42.0)

    def test_run_log_marks_casc_repair_marker_as_warning(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            log = run_logging.RunLog(Path(tmp), {"run_id": "test"})
            try:
                log("sc2_casc_repair_marker", path="D:/SC2/SC2Data/data/CASCRepair.mrk", size=1, phase="before_launch")
            finally:
                log.close()
            records = [json.loads(line) for line in (Path(tmp) / "events.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(records[-1]["event"], "sc2_casc_repair_marker")
            self.assertEqual(records[-1]["level"], "warning")


if __name__ == '__main__':
    unittest.main()
