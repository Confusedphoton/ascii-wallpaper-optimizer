"""Cancellation must stop media decoders as well as the optimizer."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from ascii_optimizer.process_control import process_group_options, terminate_process_tree


def test_cancellation_stops_descendant_processes(tmp_path):
    heartbeat = tmp_path / "heartbeat"
    child_code = """
import sys, time
from pathlib import Path
path = Path(sys.argv[1])
while True:
    with path.open('ab') as stream:
        stream.write(b'.')
    time.sleep(0.02)
"""
    parent_code = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, '-c', sys.argv[1], sys.argv[2]])
print(child.pid, flush=True)
time.sleep(60)
"""
    process = subprocess.Popen([sys.executable, "-m", "ascii_optimizer.launcher", "-u", "-c", parent_code, child_code, str(heartbeat)],
                               stdout=subprocess.PIPE, text=True, **process_group_options())
    child_pid = int(process.stdout.readline())
    try:
        deadline = time.monotonic() + 5
        while not heartbeat.exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        assert heartbeat.exists(), "Decoder subprocess did not start"
        terminate_process_tree(process)
        process.wait(timeout=5)
        time.sleep(0.1)
        size = heartbeat.stat().st_size
        time.sleep(0.15)
        assert heartbeat.stat().st_size == size, "Decoder continued running after cancellation"
    finally:
        terminate_process_tree(process)
        process.wait(timeout=5)
        process.stdout.close()
        try:
            os.kill(child_pid, signal.SIGTERM)
        except OSError:
            pass
