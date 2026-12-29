"""
The packet captures of an AIT-LDS V2 scenario, one sensor host at a time.

A scenario is a zip archive of 7-27 GB, almost all of it captures, and the only thing the datasets
need from the captures is the Zeek log of each sensor. So the archive is never stored: a web server
sends any part of a file on request (HTTP range requests), which is enough to read the index of the
archive and then the captures of one sensor. They are deleted as soon as Zeek has read them.

    archive = CaptureArchive("https://zenodo.org/records/5789064/files/santos.zip")
    archive.extract_captures("vpn", folder)     # folder/<path in the archive>, e.g. santos/gather/vpn/...

An archive on disk works in the same way: CaptureArchive(Path("santos.zip")).

The captures of a sensor are read by Zeek one after the other, in the order of their first packet
(in_packet_order), which is how the pcaps of the original DeepChronos datasets were made:

- the rotating Suricata captures of a host do not overlap in time, so this order gives the same
  packets as a chronological merge;
- attacker_0 has two tcpdump captures (dnsteal, ait.aecid.attacker.wpdiscuz) that cover almost the
  same period. One after the other, Zeek logs the overlapping traffic once per capture (the copies
  are removed later by flow hash, see ait.py), while a chronological merge would interleave the
  copies and double the packet counts of the merged flows. Only this order reproduces the flows of
  the original datasets.
"""

import gzip
import http.client
import io
import logging
import shutil
import struct
import subprocess
import time
import urllib.request
import zipfile
import zlib
from collections import defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
from typing import Iterator, Union

from src.utils.locks import replace_atomically


logger = logging.getLogger(__name__)

PCAP_SUFFIXES = (".pcap", ".pcapng", ".cap", ".pcap.gz", ".pcapng.gz", ".cap.gz")

# pcap magic numbers -> (byte order, timestamp resolution)
_PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e6),
    b"\xa1\xb2\xc3\xd4": (">", 1e6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e9),
    b"\xa1\xb2\x3c\x4d": (">", 1e9),
}

# Downloads. Zenodo sends about 4 MB/s in all, however many connections are open.
CONNECTIONS = 3
CHUNK_BYTES = 16 * 2**20
TIMEOUT_SECONDS = 60
MAX_ATTEMPTS = 30           # per chunk, about 25 minutes without network
MAX_WAIT_SECONDS = 60
FREE_SPACE_MARGIN = 5e9     # bytes that must stay free on the disk


# ----------------------------------------------------------------------
# Capture files
# ----------------------------------------------------------------------

def is_capture_name(name: str) -> bool:
    """file.pcap, file.pcapng.gz, ... and the names of Suricata, like log.pcap.1642159216."""
    name = name.lower()
    return name.endswith(PCAP_SUFFIXES) or any(part in name for part in (".pcap.", ".pcapng.", ".cap."))


def sensor_host(path: Union[str, Path]):
    """The host of a capture, from its path <...>/gather/<host>/<...>/<capture>; None for other files."""
    parts = PurePosixPath(path).parts
    if "gather" not in parts or not is_capture_name(parts[-1]):
        return None
    i = parts.index("gather")
    return parts[i + 1] if i + 1 < len(parts) - 1 else None


def first_packet_time(path: Path) -> float:
    """Timestamp of the first packet of a capture (inf for an empty capture)."""
    opener = gzip.open if path.name.lower().endswith(".gz") else open
    with opener(path, "rb") as f:
        header = f.read(24)
        if header[:4] in _PCAP_MAGIC:
            byte_order, resolution = _PCAP_MAGIC[header[:4]]
            record = f.read(16)
            if len(record) < 16:
                return float("inf")
            seconds, fraction = struct.unpack(byte_order + "II", record[:8])
            return seconds + fraction / resolution
    # pcapng and other formats: ask capinfos for the earliest packet time (epoch seconds)
    out = subprocess.run(
        ["capinfos", "-a", "-T", "-r", "-S", str(path)], check=True, capture_output=True, text=True
    ).stdout.strip().split("\t")
    try:
        return float(out[-1])
    except ValueError:
        return float("inf")


def in_packet_order(captures: list[Path]) -> list[Path]:
    """By first packet. Ties are broken by path, for a deterministic order."""
    return sorted(captures, key=lambda path: (first_packet_time(path), str(path)))


def capture_files_by_host(input_dir: Path) -> dict[str, list[Path]]:
    """Capture files under <input_dir>/<...>/gather/<host>/, per host, in first-packet order."""
    files_by_host = defaultdict(list)
    for path in Path(input_dir).rglob("*"):
        host = sensor_host(path)
        if host is not None and path.is_file():
            files_by_host[host].append(path)
    return {host: in_packet_order(files) for host, files in sorted(files_by_host.items())}


# ----------------------------------------------------------------------
# Archives, on disk or on a web server
# ----------------------------------------------------------------------

def _get_range(url: str, first: int, last: int) -> tuple[bytes, int]:
    """Bytes first..last (included) of a file on a web server, and the size of the file."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            request = urllib.request.Request(url, headers={"Range": f"bytes={first}-{last}"})
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                if response.status != 206:
                    raise RuntimeError(f"{url} does not support range requests (status {response.status})")
                data = response.read()
                size = int(response.headers["Content-Range"].rsplit("/", 1)[1])
            if len(data) != min(last, size - 1) - first + 1:
                raise ConnectionError(f"received {len(data)} bytes of {last - first + 1}")
            return data, size
        except (OSError, http.client.HTTPException) as error:      # URLError is an OSError
            code = getattr(error, "code", None)
            permanent = code is not None and 400 <= code < 500 and code not in (408, 429)
            if permanent or attempt == MAX_ATTEMPTS:
                raise
            wait = min(2**attempt, MAX_WAIT_SECONDS)
            logger.info(f"Download interrupted ({error}), attempt {attempt}, next in {wait} s")
            time.sleep(wait)


class _RemoteFile(io.RawIOBase):
    """Read-only file on a web server, for zipfile to read the index of an archive."""

    def __init__(self, url: str):
        """Ask the server for the size of the file."""
        self.url, self.position = url, 0
        self.size = _get_range(url, 0, 0)[1]

    def readable(self):
        """Always: the file is read-only."""
        return True

    def seekable(self):
        """Always: any part of the file can be requested."""
        return True

    def tell(self):
        """Position of the next byte to read."""
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        """Move to another position, without any request to the server."""
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: self.size}[whence]
        self.position = start + offset
        return self.position

    def readinto(self, buffer):
        """Request the bytes that fill the buffer, and move past them."""
        last = min(self.position + len(buffer), self.size) - 1
        if last < self.position:
            return 0
        data, _ = _get_range(self.url, self.position, last)
        buffer[: len(data)] = data
        self.position += len(data)
        return len(data)


class CaptureArchive:
    """The captures in the zip archive of a scenario, given as a path or as a URL."""

    def __init__(self, source: Union[str, Path]):
        """Read the index of the archive: a path is a local file, a string is a URL."""
        self.url = None if isinstance(source, Path) else source
        file = open(source, "rb") if self.url is None else io.BufferedReader(_RemoteFile(self.url), 2**20)
        self.zip = zipfile.ZipFile(file)
        self.captures = defaultdict(list)       # host -> entries of the archive
        for entry in self.zip.infolist():
            host = None if entry.is_dir() else sensor_host(entry.filename)
            if host is not None:
                self.captures[host].append(entry)

    def read(self, name: str) -> bytes:
        """A small file of the archive, by the end of its path (zipfile checks the checksum)."""
        found = [entry for entry in self.zip.infolist() if f"/{entry.filename}".endswith(f"/{name}")]
        if len(found) != 1:
            raise FileNotFoundError(f"{len(found)} files {name} in the archive")
        return self.zip.read(found[0])

    def extract_captures(self, host: str, folder: Path) -> list[Path]:
        """
        Write the captures of a host under folder, each checked against the checksum in the archive,
        and return them in first-packet order. A capture that is already there is complete (it is
        renamed last) and is not read again.
        """
        if host not in self.captures:
            raise FileNotFoundError(f"No captures of {host} in the archive, only of {sorted(self.captures)}")
        entries = {folder / entry.filename: entry for entry in self.captures[host]}
        missing = {path: entry for path, entry in entries.items() if not path.exists()}
        needed = sum(entry.file_size for entry in missing.values()) + FREE_SPACE_MARGIN
        folder.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(folder).free
        if missing and free < needed:
            raise OSError(f"{host} needs {needed / 1e9:.0f} GB free on the disk (now {free / 1e9:.0f} GB)")
        for path, entry in missing.items():
            if folder.resolve() not in path.resolve().parents:
                raise ValueError(f"Path outside of the folder in the archive: {entry.filename}")
            logger.info(f"Reading {entry.filename} ({entry.compress_size / 1e9:.2f} GB)")
            path.parent.mkdir(parents=True, exist_ok=True)
            replace_atomically(path, lambda tmp, entry=entry: self._extract(entry, tmp))
        return in_packet_order(list(entries))

    def _extract(self, entry: zipfile.ZipInfo, destination: Path):
        """Write one capture to destination, checked against the checksum in the archive."""
        if self.url is None:
            with self.zip.open(entry) as source, open(destination, "wb") as out:
                shutil.copyfileobj(source, out, 2**20)      # zipfile checks the checksum
            return
        if entry.compress_type == zipfile.ZIP_DEFLATED:
            inflate = zlib.decompressobj(-zlib.MAX_WBITS)
        elif entry.compress_type == zipfile.ZIP_STORED:
            inflate = None
        else:
            raise NotImplementedError(f"{entry.filename}: compression type {entry.compress_type}")
        checksum = size = 0
        with open(destination, "wb") as out:
            for chunk in self._download(entry):
                data = chunk if inflate is None else inflate.decompress(chunk)
                checksum, size = zlib.crc32(data, checksum), size + len(data)
                out.write(data)
            if inflate is not None and not inflate.eof:
                raise zipfile.BadZipFile(f"{entry.filename}: the compressed data stop early")
        if (checksum, size) != (entry.CRC, entry.file_size):
            raise zipfile.BadZipFile(f"{entry.filename}: the download does not match the checksum of the archive")

    def _download(self, entry: zipfile.ZipInfo) -> Iterator[bytes]:
        """The compressed bytes of an entry, in order, with a few chunks downloaded ahead."""
        # The data follow a header of 30 bytes, a name and an extra field, whose lengths it gives
        header, _ = _get_range(self.url, entry.header_offset, entry.header_offset + 29)
        if header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile(f"{entry.filename}: no entry at its offset")
        first = entry.header_offset + 30 + sum(struct.unpack("<HH", header[26:30]))
        end = first + entry.compress_size
        starts = iter(range(first, end, CHUNK_BYTES))
        with ThreadPoolExecutor(CONNECTIONS) as pool:
            def submit(start):
                return pool.submit(_get_range, self.url, start, min(start + CHUNK_BYTES, end) - 1)

            pending = deque(submit(start) for _, start in zip(range(CONNECTIONS), starts))
            while pending:
                chunk, _ = pending.popleft().result()
                for start in starts:
                    pending.append(submit(start))
                    break
                yield chunk
