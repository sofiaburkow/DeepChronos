"""File locks and atomic writes (src/utils/locks.py)."""

import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from src.utils.locks import FileLock, replace_atomically


REPO = Path(__file__).resolve().parents[1]


def other_process(code: str, *args, **kwargs) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", code, *map(str, args)], cwd=REPO, text=True,
                            stdout=subprocess.PIPE, env={**os.environ, "PYTHONPATH": str(REPO)}, **kwargs)


def test_a_lock_excludes_other_processes_until_released(tmp_path):
    lock = FileLock(tmp_path / "run.lock")
    assert lock.try_acquire()
    assert lock.holder().endswith(f"process {os.getpid()}")
    seen = "import sys; from src.utils.locks import FileLock; l = FileLock(sys.argv[1]); print(l.held_elsewhere(), l.try_acquire())"
    assert other_process(seen, lock.path).communicate()[0].split() == ["True", "False"]
    lock.release()
    assert other_process(seen, lock.path).communicate()[0].split() == ["False", "True"]


def test_a_process_waits_for_the_lock_then_takes_it(tmp_path):
    lock = FileLock(tmp_path / "run.lock")
    lock.acquire()
    waiter = other_process(
        "import sys, time; import src.utils.locks as locks; locks.POLL_SECONDS = 0.05; "
        "l = locks.FileLock(sys.argv[1]); l.acquire(on_wait=lambda holder: print('waiting', flush=True)); "
        "print('acquired', time.time(), flush=True)", lock.path)
    assert waiter.stdout.readline().strip() == "waiting"
    time.sleep(0.3)
    released_at = time.time()
    lock.release()
    word, acquired_at = waiter.communicate(timeout=10)[0].split()
    assert word == "acquired" and float(acquired_at) >= released_at


def test_a_failed_write_leaves_the_previous_file_and_no_temporary(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text("old")

    def write_half_then_fail(tmp):
        tmp.write_text("ne")
        raise KeyboardInterrupt  # killed while writing

    with pytest.raises(KeyboardInterrupt):
        replace_atomically(path, write_half_then_fail)
    assert path.read_text() == "old"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["metrics.json"]


def test_numpy_writers_keep_the_file_name(tmp_path):
    replace_atomically(tmp_path / "features.npy", lambda tmp: np.save(tmp, np.arange(3)))
    replace_atomically(tmp_path / "split.npz", lambda tmp: np.savez(tmp, a=np.arange(2)))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["features.npy", "split.npz"]
    assert np.load(tmp_path / "features.npy").tolist() == [0, 1, 2]


def test_a_folder_replaces_the_remains_of_an_interrupted_one(tmp_path):
    target = tmp_path / "netflows"
    (target / "partial").mkdir(parents=True)  # an extraction killed half-way, before this code

    def extract(tmp):
        tmp.mkdir()
        (tmp / "a.csv").write_text("whole")

    replace_atomically(target, extract)
    assert sorted(p.name for p in target.iterdir()) == ["a.csv"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["netflows"]


def test_the_remains_of_a_crash_are_hidden_from_the_pipeline_globs(tmp_path):
    seen = {}

    def crash(tmp):
        tmp.write_bytes(b"part of a capture")
        seen["listing"] = sorted(p.name for p in tmp_path.glob("log_*.pcap"))
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        replace_atomically(tmp_path / "log_attacker_0.pcap", crash)
    assert seen["listing"] == []
