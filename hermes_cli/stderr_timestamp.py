"""Run a child process while prefixing each stdout and stderr line with a timestamp."""

from __future__ import annotations

import argparse
import io
import os
import re
import signal
import stat
import subprocess
import sys
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import IO, BinaryIO, Sequence, TextIO, cast

EXTERNAL_SUPERVISOR_FLAG = "--external-supervisor"
_LAUNCHD_LABEL_ENV = "HERMES_LAUNCHD_LABEL"
# gateway.restart.GATEWAY_FATAL_CONFIG_EXIT_CODE. This wrapper is a launcher boot
# file: it runs from a source slice and stays stdlib-only.
_GATEWAY_FATAL_CONFIG_EXIT_CODE = 78

_TIMESTAMP_PREFIX = re.compile(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2},\d{3}(?:\s|$)")
# A grandchild that inherited stdout can hold the pipe open after the child exits; the
# wrapper must still exit with the child's status so launchd KeepAlive sees it.
_STDOUT_DRAIN_TIMEOUT_S = 5.0


def timestamp() -> str:
    """Local time in logging.Formatter's default ``%(asctime)s`` shape, which ``hermes logs --since`` parses."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S,%f")[:23]


def stamp_line(line: str) -> str:
    """*line* with a leading :func:`timestamp` (kept as-is if it already has one) and one ``\\n``."""
    rendered = line.rstrip("\r\n")
    prefix = "" if _TIMESTAMP_PREFIX.match(rendered) else f"{timestamp()} "
    return f"{prefix}{rendered}\n"


def _write_timestamped_line(log_file: TextIO, line: str) -> None:
    log_file.write(stamp_line(line))
    log_file.flush()


class RollingTextLog(io.TextIOBase):
    """Append text under a stable POSIX lock, keeping three previous generations."""

    def __init__(self, path: Path, *, max_bytes: int = 5 * 1024 * 1024) -> None:
        self.name = str(path)
        self._path = path
        self._lock_path = path.with_name(f".{path.name}.lock")
        self._max_bytes = max_bytes

    def _open_append(self, path: Path) -> BinaryIO:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NOFOLLOW, 0o600)
        return os.fdopen(fd, "ab")

    def write(self, text: str) -> int:
        import fcntl

        if self.closed:
            raise ValueError("I/O operation on closed log")
        payload = text.encode("utf-8", errors="replace")
        if not payload:
            return 0
        with self._open_append(self._lock_path) as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            try:
                info = self._path.lstat()
            except FileNotFoundError:
                info = None
            if info is not None:
                if not stat.S_ISREG(info.st_mode):
                    raise OSError(f"Log path is not a regular file: {self.name}")
                if info.st_size and info.st_size + len(payload) > self._max_bytes:
                    for index in (2, 1, 0):
                        source = self._path.with_name(f"{self._path.name}.{index}") if index else self._path
                        dest = self._path.with_name(f"{self._path.name}.{index + 1}")
                        try:
                            source.replace(dest)
                        except FileNotFoundError:
                            continue
            # Each write owns a fresh descriptor. No other process can reopen
            # the file until this payload is flushed and the descriptor shuts.
            with self._open_append(self._path) as output:
                output.write(payload)
        return len(text)


def _open_log(log_path: Path, *, rotate: bool = False) -> TextIO:
    if rotate:
        return cast(TextIO, RollingTextLog(log_path))
    log_path.parent.mkdir(parents=True, exist_ok=True)
    return log_path.open("a", encoding="utf-8", buffering=1)


def _report_log_failure(log_path: Path, exc: OSError) -> None:
    # In supervised rotation this goes to launchd's bootstrap stream, which
    # is distinct from both rolling destinations. Never stop reading the pipe.
    try:
        print(f"Hermes could not write {log_path.name} ({exc.strerror or type(exc).__name__}); "
              "continuing to drain the child stream.", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _copy_to_log(source: IO[bytes], log_path: Path, *, rotate: bool = False) -> None:
    needs_directory = rotate
    reported = False
    with _open_log(log_path, rotate=rotate) as log_file:
        for raw_line in iter(source.readline, b""):
            try:
                if needs_directory:
                    log_path.parent.mkdir(parents=True, exist_ok=True)
                    needs_directory = False
                _write_timestamped_line(log_file, raw_line.decode("utf-8", errors="replace"))
            except OSError as exc:
                if not rotate:
                    raise
                needs_directory = isinstance(exc, FileNotFoundError)
                if not reported:
                    _report_log_failure(log_path, exc)
                    reported = True


def _copy_stdout_with_timestamps(
    stdout: BinaryIO, log_path: Path | None = None, *, rotate: bool = False,
) -> None:
    if log_path is not None:
        _copy_to_log(stdout, log_path, rotate=rotate)
        return
    # fd 1 is the caller's target (launchd appends it to gateway.log, the logging handler's
    # file), so lines keep their destination and gain the stamp `hermes logs --since` needs.
    with open(1, "w", encoding="utf-8", buffering=1, closefd=False) as out:
        for raw_line in iter(stdout.readline, b""):
            _write_timestamped_line(out, raw_line.decode("utf-8", errors="replace"))


def _install_signal_forwarders(proc: subprocess.Popen[bytes]) -> dict[int, object]:
    def _forward(signum: int, _frame: object) -> None:
        try:
            proc.send_signal(signum)
        except ProcessLookupError:
            pass

    previous: dict[int, object] = {}
    # SIGUSR1 is the gateway's drain-aware restart request. launchd owns THIS wrapper's PID,
    # so `hermes update` signals us, not the gateway; an unforwarded SIGUSR1 kills the wrapper
    # (Python's default action), launchd tears the group down with SIGTERM and applies its
    # ~60 s crash back-off per sibling profile (#101426). SIGUSR2 is the gateway's
    # faulthandler stack-dump request (gateway/run_startup.py); unforwarded it terminates
    # the wrapper the same way instead of dumping stacks.
    forwarded = (
        signal.SIGTERM,
        signal.SIGINT,
        getattr(signal, "SIGHUP", None),
        getattr(signal, "SIGUSR1", None),
        getattr(signal, "SIGUSR2", None),
    )
    for signum in forwarded:
        if signum is not None:
            try:
                previous[signum] = signal.getsignal(signum)
                signal.signal(signum, _forward)
            except (OSError, RuntimeError, ValueError):
                previous.pop(signum, None)
    return previous


def _is_hermes_gateway_run_argv(command: Sequence[str]) -> bool:
    """True for Hermes ``gateway run`` argv this wrapper is allowed to upgrade.

    The wrapper is generic. Only historical/current Hermes gateway shapes get ``--external-
    supervisor``; an arbitrary launchd child must not be marked as gateway-supervised (#87005).
    """
    try:
        from gateway.status import looks_like_gateway_command_line
    except Exception:
        return False
    return bool(looks_like_gateway_command_line(" ".join(str(part) for part in command)))


def _child_launchd_label_env(environ: Mapping[str, str] | None = None) -> dict[str, str]:
    """Env vars that carry this wrapper's launchd identity to the grandchild.

    launchd stamps ``XPC_SERVICE_NAME=<job label>`` only on this wrapper (its direct child; an
    interactive shell has none, the grandchild sees ``XPC_SERVICE_NAME=0``). Re-exporting the
    label lets the gateway resolve its job without it (the stop-drain cap reading the live
    ``ExitTimeOut``, the exit-75 restart route, the control-socket supervisor declaration — all
    via ``gateway.restart.launchd_job_label``). Only ``ai.hermes.*`` labels are exported;
    app-coalition labels are meaningless as a job identity.
    """
    env = os.environ if environ is None else environ
    for variable in ("XPC_SERVICE_NAME", _LAUNCHD_LABEL_ENV):
        label = str(env.get(variable, "") or "").strip()
        if label.startswith("ai.hermes"):
            return {_LAUNCHD_LABEL_ENV: label}
    return {}


def _prepare_child_command(command: Sequence[str], environ: Mapping[str, str] | None = None) -> list[str]:
    """Return the argv to exec, upgrading stale launchd-wrapped gateway commands.

    launchd stamps ``XPC_SERVICE_NAME=<job label>`` only on this wrapper (its direct child; an
    interactive shell has none, the grandchild sees ``XPC_SERVICE_NAME=0``). Newly generated
    plists put ``--external-supervisor`` on the inner ``gateway run`` so ``hermes update`` can see
    the flag on the live process argv.
    """
    argv = [str(part) for part in command]
    env = os.environ if environ is None else environ
    xpc_service = str(env.get("XPC_SERVICE_NAME", "")).strip()
    if EXTERNAL_SUPERVISOR_FLAG not in argv and xpc_service and xpc_service != "0" and _is_hermes_gateway_run_argv(argv):
        argv.append(EXTERNAL_SUPERVISOR_FLAG)
    return argv


def _child_returncode_for_supervisor(command: Sequence[str], returncode: int) -> int:
    """Exit status the launchd wrapper reports for *returncode* from *command*.

    Signal deaths stay 128+N. Gateway EX_CONFIG (78) becomes 0 so
    ``KeepAlive.SuccessfulExit=false`` parks the job instead of crash-looping;
    a non-gateway child that happens to exit 78 is left alone.
    """
    if returncode < 0:
        return 128 + abs(returncode)
    if returncode == _GATEWAY_FATAL_CONFIG_EXIT_CODE and _is_hermes_gateway_run_argv(command):
        return 0
    return returncode


def _parse_args(argv: Sequence[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a command and route each timestamped stdout and stderr line."
    )
    parser.add_argument("--error-log", required=True, type=Path)
    parser.add_argument("--stdout-log", type=Path, help="Own the child stdout log instead of inheriting fd 1")
    parser.add_argument("--rotate", action="store_true", help="Rotate owned logs at 5 MiB and keep three backups (POSIX)")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args(argv)
    if args.command and args.command[0] == "--":
        args.command = args.command[1:]
    if not args.command:
        parser.error("missing command after --")
    if args.rotate and os.name != "posix":
        parser.error("--rotate requires POSIX file locking")
    if args.stdout_log is not None and args.stdout_log.resolve() == args.error_log.resolve():
        parser.error("--stdout-log and --error-log must be different files")
    return args


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    log_path: Path = args.error_log

    try:
        proc = subprocess.Popen(
            _prepare_child_command(args.command),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env={**os.environ, **_child_launchd_label_env()},
        )
    except OSError as exc:
        try:
            if args.rotate:
                log_path.parent.mkdir(parents=True, exist_ok=True)
            with _open_log(log_path, rotate=args.rotate) as log_file:
                _write_timestamped_line(log_file, f"failed to start stderr-timestamped command: {exc}")
        except OSError as log_exc:
            if not args.rotate:
                raise
            _report_log_failure(log_path, log_exc)
        return 127

    assert proc.stdout is not None and proc.stderr is not None
    stdout_pump = threading.Thread(  # health: allow HX012 -- boot wrapper writes explicit paths without profile scope
        target=_copy_stdout_with_timestamps, args=(proc.stdout, args.stdout_log),
        kwargs={"rotate": args.rotate}, daemon=True,
    )
    stdout_pump.start()
    previous_handlers = _install_signal_forwarders(proc)
    try:
        _copy_to_log(proc.stderr, log_path, rotate=args.rotate)
        # Keep forwarding until the child has actually exited: a signal that lands between
        # its stderr EOF and wait() would otherwise kill the wrapper with the default action.
        returncode = proc.wait()
        stdout_pump.join(_STDOUT_DRAIN_TIMEOUT_S)
    finally:
        proc.stderr.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    return _child_returncode_for_supervisor(args.command, returncode)


if __name__ == "__main__":
    sys.exit(main())
