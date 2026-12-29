"""
File locks, so that two processes never train the same run, and atomic file writes, so that a
process killed while writing never leaves a partial file behind. Adapted from MIA_Bench
(src/utils/locks.py).

A lock is the operating system's lock on a file (POSIX record lock, fcntl). The system releases
it when its process ends, even a killed one, so a crashed job never leaves a lock behind; the
lock files stay in the folders and hold no lock once their job has ended.

replace_atomically writes a file (or a folder) under a temporary name, forces it to disk, then
renames it: readers see the old file or the new one, never part of one, also after a crash of the
machine (a rename alone can reach the disk before the data it names). Every output that a later
run takes as done because it exists (checkpoints, run outputs, dataset stages) is written so.
"""

import fcntl
import os
import shutil
import socket
import time
from pathlib import Path
from typing import Callable, Optional


# Seconds between two attempts to take a lock that another process holds
POLL_SECONDS = 5.0


class FileLock:
    """
    Exclusive lock on a file, shared by every process that locks the same path.

    POSIX locks belong to a process, and closing any descriptor of the file releases them: use one
    FileLock per path in a process (this class reads a held lock file through its own descriptor).
    """

    def __init__(self, path: Path):
        """The lock on the file at path, not taken yet (the file is created when it is taken)."""
        self.path = Path(path).absolute()
        self._fd: Optional[int] = None

    def try_acquire(self) -> bool:
        """Take the lock if no other process holds it; returns whether this process holds it."""
        if self._fd is not None:
            return True
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            return False
        self._fd = fd
        os.ftruncate(fd, 0)
        os.pwrite(fd, f"{socket.gethostname()}, process {os.getpid()}".encode(), 0)
        return True

    def acquire(self, on_wait: Optional[Callable[[str], None]] = None):
        """Take the lock, waiting while another process holds it; before waiting, call on_wait(holder)."""
        if self.try_acquire():
            return
        if on_wait is not None:
            on_wait(self.holder())
        while not self.try_acquire():
            time.sleep(POLL_SECONDS)

    def release(self):
        """Give the lock back; nothing happens if this process does not hold it."""
        if self._fd is None:
            return
        try:
            fcntl.lockf(self._fd, fcntl.LOCK_UN)
        finally:
            os.close(self._fd)
            self._fd = None

    def held_elsewhere(self) -> bool:
        """Whether another process holds the lock now."""
        if self._fd is not None or not self.path.exists():
            return False
        fd = os.open(self.path, os.O_RDWR)
        try:
            fcntl.lockf(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return True
        else:
            fcntl.lockf(fd, fcntl.LOCK_UN)
            return False
        finally:
            os.close(fd)

    def holder(self) -> str:
        """Who holds (or last held) the lock: 'host, process PID'."""
        try:
            if self._fd is not None:
                return os.pread(self._fd, 512, 0).decode().strip() or "unknown"
            return self.path.read_text().strip() or "unknown"
        except OSError:
            return "unknown"

    def __enter__(self) -> "FileLock":
        """Take the lock, waiting for it if needed: `with FileLock(path): ...`."""
        self.acquire()
        return self

    def __exit__(self, *exc_info):
        """Release the lock, also after an error."""
        self.release()


def _sync(path: Path):
    """Force a file's data to disk (F_FULLFSYNC on macOS, where fsync stops at the drive's cache)."""
    if path.is_dir():
        os.sync()  # a whole folder (an extracted archive): flush every file system buffer
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        if hasattr(fcntl, "F_FULLFSYNC"):
            fcntl.fcntl(fd, fcntl.F_FULLFSYNC)
        else:
            os.fsync(fd)
    finally:
        os.close(fd)


def _sync_folder(path: Path):
    """Force a rename in the folder to disk (not supported everywhere, then a no-op)."""
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _remove(path: Path):
    """Delete a file, a link or a whole folder, if it exists."""
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path, ignore_errors=True)
    elif path.exists() or path.is_symlink():
        path.unlink()


def replace_atomically(path: Path, write: Callable[[Path], None]):
    """
    Write path through write(temporary_path), force it to disk, then rename it to path. The
    temporary name is hidden (a leading dot: the pipeline's globs, such as log_*.pcap, never take
    the remains of a crash for an output), keeps the suffix of path (np.save and np.savez add
    theirs otherwise, pandas infers compression from it) and names the process, so that two
    processes writing the same file at once leave one whole file. A folder replaces an older
    folder at path (the remains of an interrupted earlier write).
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.{socket.gethostname()}.{os.getpid()}.tmp{path.suffix}")
    try:
        write(temporary)
        _sync(temporary)
        if temporary.is_dir() and path.exists():
            _remove(path)
        os.replace(temporary, path)
        _sync_folder(path.parent)
    finally:
        _remove(temporary)


def write_text_atomically(path: Path, text: str):
    """Write a text file whole or not at all (see replace_atomically)."""
    replace_atomically(path, lambda tmp: tmp.write_text(text))
