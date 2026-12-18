"""Local Windows startup compatibility for BurnySC2's legacy run_game entry."""

import asyncio
import errno
import hashlib
import logging
import math
import os
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from functools import partial
from pathlib import Path

from sc2 import main as sc2_main
from sc2 import paths as sc2_paths
from sc2.sc2process import SC2Process
from sc2.client import Client
from sc2.protocol import ProtocolError

if os.name == "nt":
    import msvcrt
else:
    import fcntl


logger = logging.getLogger(__name__)

DEFAULT_STARTUP_LOCK_TIMEOUT = 180.0
DEFAULT_STARTUP_LOCK_POLL_INTERVAL = 0.1
DEFAULT_STARTUP_PING_TIMEOUT = 15.0
# Override the default wait timeout (seconds) for the cross-process SC2 startup lock.
_STARTUP_LOCK_TIMEOUT_ENV = "JEV_SC2_STARTUP_LOCK_TIMEOUT"


def _safe_emit(event_sink, kind: str, **payload) -> None:
    if not event_sink:
        return
    try:
        event_sink(kind, **payload)
    except Exception:
        logger.debug("Failed to emit %s event", kind, exc_info=True)


def _default_startup_lock_timeout() -> float:
    raw = os.environ.get(_STARTUP_LOCK_TIMEOUT_ENV)
    if not raw:
        return DEFAULT_STARTUP_LOCK_TIMEOUT
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    if not math.isfinite(value) or value < 0:
        logger.warning("Ignoring invalid %s=%r; using %.1fs", _STARTUP_LOCK_TIMEOUT_ENV, raw,
                       DEFAULT_STARTUP_LOCK_TIMEOUT)
        return DEFAULT_STARTUP_LOCK_TIMEOUT
    return value


def _default_startup_lock_dir() -> Path:
    if os.name == "nt":
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            return Path(local_app_data) / "Jev_Star" / "locks"
        try:
            return Path.home() / "AppData" / "Local" / "Jev_Star" / "locks"
        except RuntimeError:
            return Path(tempfile.gettempdir()) / "Jev_Star" / "locks"
    xdg_cache = os.environ.get("XDG_CACHE_HOME")
    if xdg_cache:
        return Path(xdg_cache) / "jev-star" / "locks"
    try:
        return Path.home() / ".cache" / "jev-star" / "locks"
    except RuntimeError:
        return Path(tempfile.gettempdir()) / "jev-star" / "locks"


def resolve_sc2_install_root(base_dir=None) -> Path | None:
    """Return the normalized StarCraft II installation root, or None if unavailable."""
    candidate = base_dir
    if candidate is None:
        try:
            candidate = sc2_paths.Paths.BASE
        except Exception:
            return None
    if not candidate:
        return None
    return Path(os.path.realpath(str(candidate)))


def find_casc_repair_marker(install_root) -> Path | None:
    """Return the path to Blizzard's CASCRepair.mrk file if present under install_root."""
    if not install_root:
        return None
    marker = Path(install_root) / "SC2Data" / "data" / "CASCRepair.mrk"
    try:
        return marker if marker.is_file() else None
    except OSError:
        return None


def _casc_repair_diagnostic(marker: Path) -> tuple[str, int | None]:
    size = None
    with suppress(OSError):
        size = marker.stat().st_size
    size_detail = f" ({size} bytes)" if size is not None else ""
    message = (
        f"Detected StarCraft II CASC repair marker at {marker}{size_detail}. "
        "Concurrent SC2 cold starts or an interrupted update can leave this marker behind and "
        "cause SC2 to refuse startup. Jev_Star does not delete it automatically; inspect/remove "
        "the marker or run Battle.net Scan & Repair before retrying."
    )
    return message, size


def _startup_lock_path(install_root=None, lock_dir=None) -> Path:
    if install_root:
        key = os.path.normcase(os.path.realpath(str(install_root)))
    else:
        key = "default"
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]
    directory = Path(lock_dir) if lock_dir is not None else _default_startup_lock_dir()
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"jev-star-sc2-startup-{digest}.lock"


def _try_lock_fd(fd: int) -> bool:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as exc:
            if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK) or getattr(exc, "winerror", None) in (32, 33):
                return False
            raise
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN):
            return False
        raise


def _unlock_fd(fd: int) -> None:
    if os.name == "nt":
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(fd, fcntl.LOCK_UN)


@asynccontextmanager
async def sc2_startup_lock(
    install_root=None,
    *,
    timeout: float | None = None,
    poll_interval: float = DEFAULT_STARTUP_LOCK_POLL_INTERVAL,
    lock_dir=None,
    event_sink=None,
):
    """Serialize SC2 cold startup across processes sharing the same SC2 installation root."""
    if timeout is None:
        timeout = _default_startup_lock_timeout()
    if not math.isfinite(timeout) or timeout < 0:
        raise ValueError("startup lock timeout must be a finite non-negative number")
    if not math.isfinite(poll_interval) or poll_interval <= 0:
        raise ValueError("startup lock poll_interval must be a finite positive number")

    lock_path = _startup_lock_path(install_root, lock_dir=lock_dir)
    root_text = str(install_root) if install_root else None
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
    locked = False
    started = time.monotonic()
    deadline = started + timeout
    waiting_emitted = False
    acquired_at = started
    try:
        while not _try_lock_fd(fd):
            now = time.monotonic()
            if now >= deadline:
                raise TimeoutError(
                    f"Timed out after {timeout:.1f}s waiting for SC2 startup lock ({lock_path})"
                )
            if not waiting_emitted:
                waiting_emitted = True
                _safe_emit(
                    event_sink,
                    "sc2_startup_lock_waiting",
                    lock_path=str(lock_path),
                    install_root=root_text,
                    timeout_seconds=timeout,
                )
            await asyncio.sleep(min(poll_interval, max(0.0, deadline - now)))
        locked = True
        acquired_at = time.monotonic()
        _safe_emit(
            event_sink,
            "sc2_startup_lock_acquired",
            lock_path=str(lock_path),
            install_root=root_text,
            wait_seconds=round(acquired_at - started, 3),
        )
        yield lock_path
    finally:
        try:
            if locked:
                with suppress(OSError):
                    _unlock_fd(fd)
        finally:
            with suppress(OSError):
                os.close(fd)
        if locked:
            _safe_emit(
                event_sink,
                "sc2_startup_lock_released",
                lock_path=str(lock_path),
                install_root=root_text,
                held_seconds=round(time.monotonic() - acquired_at, 3),
            )


class _RealtimeGameEnded(BaseException):
    """Terminal control flow bypasses bot handlers for ordinary step failures."""


class RealtimeObservationClient(Client):
    """Poll present observations so a future-frame request cannot hide game end."""

    async def _execute(self, **kwargs):
        try:
            return await super()._execute(**kwargs)
        except ProtocolError as exc:
            # A realtime game can end between observation and an ability query
            # or action. Obtain the actual outcome before leaving the bot loop.
            gameplay_request = bool(set(kwargs) & {"query", "action", "game_info", "data", "step"})
            if not gameplay_request or not exc.is_game_over_error:
                raise
            await self.observation()
            if not self._game_result:
                raise
            raise _RealtimeGameEnded() from exc

    async def observation(self, game_loop=None):
        while True:
            result = await super().observation()
            if (game_loop is None or self._game_result
                    or result.observation.player_result
                    or result.observation.observation.game_loop >= game_loop):
                return result
            # Preserve the SDK's requested callback frame, while checking terminal
            # results even if SC2 has stopped advancing before that frame.
            await asyncio.sleep(0.02)


class WindowedSC2Process(SC2Process):
    def __init__(self, *args, **kwargs):
        self._event_sink = kwargs.pop("event_sink", None)
        self._serialize_startup = kwargs.pop("serialize_startup", True)
        self._startup_lock_timeout = kwargs.pop("startup_lock_timeout", None)
        self._startup_lock_dir = kwargs.pop("startup_lock_dir", None)
        self._startup_ping_timeout = kwargs.pop("startup_ping_timeout", DEFAULT_STARTUP_PING_TIMEOUT)
        self._install_root = kwargs.pop("install_root", None)
        kwargs.setdefault("resolution", (1280, 720))
        kwargs.setdefault("placement", (50, 50))
        super().__init__(*args, **kwargs)

    def _report_casc_repair_marker(self, marker: Path, *, phase: str) -> str:
        message, size = _casc_repair_diagnostic(marker)
        logger.warning("%s", message)
        _safe_emit(getattr(self, "_event_sink", None), "sc2_casc_repair_marker",
                   path=str(marker), size=size, phase=phase)
        return message

    def _clean_unstarted(self) -> None:
        if hasattr(self, "_process") and hasattr(self, "_tmp_dir"):
            with suppress(Exception):
                self._clean(verbose=False)

    async def _probe_api_ready(self, controller) -> None:
        ping = getattr(controller, "ping", None)
        if ping is None:
            return
        timeout = getattr(self, "_startup_ping_timeout", DEFAULT_STARTUP_PING_TIMEOUT)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("startup ping timeout must be a finite positive number")
        task = asyncio.create_task(ping())
        try:
            done, _ = await asyncio.wait({task}, timeout=timeout)
            if not done:
                with suppress(Exception):
                    await self._close_connection()
                task.cancel()
                with suppress(BaseException):
                    await task
                raise TimeoutError(f"SC2 API readiness ping exceeded {timeout:.1f} seconds")
            task.result()
        except BaseException:
            if not task.done():
                with suppress(Exception):
                    await self._close_connection()
                task.cancel()
                with suppress(BaseException):
                    await task
            raise

    async def __aenter__(self):
        if not getattr(self, "_serialize_startup", True):
            return await super().__aenter__()
        install_root = resolve_sc2_install_root(getattr(self, "_install_root", None))
        entered_super = False
        try:
            async with sc2_startup_lock(
                install_root,
                timeout=getattr(self, "_startup_lock_timeout", None),
                lock_dir=getattr(self, "_startup_lock_dir", None),
                event_sink=getattr(self, "_event_sink", None),
            ):
                marker = find_casc_repair_marker(install_root)
                if marker is not None:
                    self._report_casc_repair_marker(marker, phase="before_launch")
                entered_super = True
                try:
                    controller = await super().__aenter__()
                    try:
                        await self._probe_api_ready(controller)
                    except BaseException:
                        with suppress(Exception):
                            await self._close_connection()
                        with suppress(Exception):
                            self._clean()
                        raise
                    return controller
                except BaseException as exc:
                    post_marker = find_casc_repair_marker(install_root)
                    if post_marker is not None:
                        message = self._report_casc_repair_marker(post_marker, phase="after_failure")
                        if type(exc) in (RuntimeError, TimeoutError) and "CASCRepair.mrk" not in str(exc):
                            raise type(exc)(f"{exc} {message}") from exc
                    raise
        except BaseException:
            if not entered_super:
                self._clean_unstarted()
            raise

    async def _connect(self):
        emit = getattr(self, "_event_sink", None)
        if emit:
            emit("sc2_process_started", pid=self._process.pid, host=self._host,
                 port=self._port, display_arguments=self._arguments)
        connection = asyncio.create_task(super()._connect())
        try:
            for _ in range(60):
                if self._process.poll() is not None:
                    if emit:
                        emit("sc2_startup_error", pid=self._process.pid, exit_code=self._process.returncode,
                             error="process_exited_before_api_connection")
                    raise RuntimeError("SC2 exited during startup; inspect its Graphics log.")
                done, _ = await asyncio.wait({connection}, timeout=1)
                if done:
                    result = connection.result()
                    if emit:
                        emit("sc2_connected", pid=self._process.pid)
                    return result
            raise TimeoutError("SC2 startup exceeded 60 seconds")
        finally:
            if not connection.done():
                connection.cancel()
                with suppress(asyncio.CancelledError):
                    await connection


def run_windowed_game(*args, **kwargs):
    # run_game in SDK 6.5 has no sc2_config parameter. Limit its process factory
    # override to this invocation; no installed SDK or other process is modified.
    previous = sc2_main.SC2Process
    previous_client = sc2_main.Client
    previous_play_ai = sc2_main._play_game_ai
    event_sink = kwargs.pop("event_sink", None)
    serialize_startup = kwargs.pop("serialize_startup", True)
    startup_lock_timeout = kwargs.pop("startup_lock_timeout", None)
    if os.name == "nt":
        sc2_main.SC2Process = partial(
            WindowedSC2Process,
            event_sink=event_sink,
            serialize_startup=serialize_startup,
            startup_lock_timeout=startup_lock_timeout,
        )
    if kwargs.get("realtime", False):
        sc2_main.Client = RealtimeObservationClient

        async def play_ai(client, player_id, ai, *play_args, **play_kwargs):
            try:
                return await previous_play_ai(client, player_id, ai, *play_args, **play_kwargs)
            except _RealtimeGameEnded:
                result = client._game_result[player_id]
                await ai.on_end(result)
                return result

        sc2_main._play_game_ai = play_ai
    try:
        return sc2_main.run_game(*args, **kwargs)
    finally:
        sc2_main.SC2Process = previous
        sc2_main.Client = previous_client
        sc2_main._play_game_ai = previous_play_ai
