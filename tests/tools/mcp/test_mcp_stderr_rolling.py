"""The MCP stderr log rolls to the next generation while a server keeps writing."""

from pathlib import Path

import pytest

from hermes_constants import (
    hermes_home_key,
    reset_hermes_home_override,
    set_hermes_home_override,
)
from tools.mcp.runtime import shutdown_mcp_servers
from tools.mcp.transport import _StderrTee, _get_mcp_stderr_log, _write_stderr_log_header


@pytest.mark.platforms("posix")
def test_live_mcp_stderr_rolls_from_one_file_to_the_next(tmp_path):
    token = set_hermes_home_override(tmp_path)
    try:
        log = _get_mcp_stderr_log()
        active = Path(log.name)
        with active.open("wb") as old:
            old.write(b"older output\n")
            old.truncate(5 * 1024 * 1024)
        _write_stderr_log_header("fresh")
        tee = _StderrTee(log)
        try:
            tee.sink.write(b"live MCP line\n")
        finally:
            assert tee.close() == "live MCP line\n"
        assert active.with_suffix(".log.1").stat().st_size == 5 * 1024 * 1024
        live = active.read_text()
        assert "starting MCP server 'fresh'" in live and "live MCP line" in live
    finally:
        shutdown_mcp_servers(scope=hermes_home_key(tmp_path))
        reset_hermes_home_override(token)
