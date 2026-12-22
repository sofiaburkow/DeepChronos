"""
One capture file per sensor host, from the gather/ directory of an AIT-LDS V2 scenario.

The captures of a host are concatenated (``mergecap -a``) in the order of their first packet,
which is how the pcaps of the original DeepChronos datasets were assembled:

- the rotating Suricata captures of a host do not overlap in time, so concatenating them in
  first-packet order gives the same file as a chronological merge;
- attacker_0 has two tcpdump captures (dnsteal, ait.aecid.attacker.wpdiscuz) that cover almost
  the same period. Concatenated, Zeek logs the overlapping traffic once per capture (the copies
  are removed later by flow hash, see ait.py), while a chronological merge would interleave the
  copies and double the packet counts of the merged flows. Only the concatenation reproduces
  the flows of the original datasets.

The order and inputs are recorded in a manifest next to the outputs (ASSEMBLY_MANIFEST), so
pcaps assembled differently (e.g. by an earlier version of this module) are rebuilt.
"""

import gzip
import json
import shutil
import struct
import subprocess
from collections import defaultdict
from pathlib import Path

from src.utils.locks import replace_atomically, write_text_atomically

ASSEMBLY_VERSION = 2
ASSEMBLY_MANIFEST = "assembly.json"

PCAP_SUFFIXES = (
    ".pcap",
    ".pcapng",
    ".cap",
    ".pcap.gz",
    ".pcapng.gz",
    ".cap.gz",
)

# pcap magic numbers -> (byte order, timestamp resolution)
_PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e6),
    b"\xa1\xb2\xc3\xd4": (">", 1e6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e9),
    b"\xa1\xb2\x3c\x4d": (">", 1e9),
}


def is_capture_file(path: Path) -> bool:
    name = path.name.lower()
    # Match standard suffixes (e.g., file.pcap, file.pcapng)
    if any(name.endswith(s) for s in PCAP_SUFFIXES):
        return True
    # Also match suricata-style names like log.pcap.1642159216
    if ".pcap." in name or ".pcapng." in name or ".cap." in name:
        return True
    return False


def _mergecap() -> str:
    mergecap = shutil.which("mergecap")
    if mergecap is None:
        raise RuntimeError(
            "mergecap was not found in PATH. Install the Wireshark CLI tools, e.g. "
            "`brew install wireshark` or `apt install wireshark-common`."
        )
    return mergecap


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


def concatenate_captures(input_files: list[Path], output_file: Path) -> None:
    """Concatenate captures, in the given order, into a pcap file."""
    print(f"Concatenating {len(input_files)} capture(s) into {output_file.name}...")
    replace_atomically(output_file, lambda tmp: subprocess.run(
        [_mergecap(), "-a", "-F", "pcap", "-w", str(tmp), *[str(p) for p in input_files]], check=True))


def capture_files_by_host(input_dir: Path) -> dict[str, list[Path]]:
    """Capture files under gather/<host>/, per host, in first-packet order."""
    files_by_host = defaultdict(list)
    for file_path in input_dir.rglob("*"):
        if not (file_path.is_file() and is_capture_file(file_path)):
            continue
        parts = file_path.parts
        if "gather" not in parts:
            continue
        i = parts.index("gather")
        if i + 1 < len(parts) - 1:
            files_by_host[parts[i + 1]].append(file_path)
    # Ties (same first packet) are broken by path, for a deterministic order
    return {
        host: sorted(files, key=lambda p: (first_packet_time(p), str(p)))
        for host, files in sorted(files_by_host.items())
    }


def read_manifest(output_dir: Path) -> dict:
    path = output_dir / ASSEMBLY_MANIFEST
    return json.loads(path.read_text()) if path.exists() else {}


def assembly_is_current(output_dir: Path, hosts: list[str]) -> bool:
    """True if the pcaps of `hosts` exist and were assembled by this version of the module."""
    manifest = read_manifest(output_dir)
    return (
        manifest.get("version") == ASSEMBLY_VERSION
        and all(host in manifest.get("hosts", {}) for host in hosts)
        and all((output_dir / f"log_{host}.pcap").exists() for host in hosts)
    )


def assemble_host_pcaps(input_dir: Path, output_dir: Path, hosts: list[str] | None = None) -> dict:
    """
    Write output_dir/log_<host>.pcap for every host under input_dir/gather/ (or only `hosts`)
    and the manifest. Returns the manifest.
    """
    files_by_host = capture_files_by_host(input_dir)
    if hosts is not None:
        missing = [h for h in hosts if h not in files_by_host]
        if missing:
            raise FileNotFoundError(f"No capture files under gather/ for hosts {missing}")
        files_by_host = {h: files_by_host[h] for h in hosts}
    if not files_by_host:
        raise FileNotFoundError(f"No capture files found under {input_dir}/gather/")

    manifest = {"version": ASSEMBLY_VERSION, "method": "mergecap -a, first-packet order", "hosts": {}}
    for host, files in files_by_host.items():
        print(f"\n{host}: {len(files)} capture file(s)")
        for f in files:
            print(f"  {f.relative_to(input_dir)}")
        concatenate_captures(files, output_dir / f"log_{host}.pcap")
        manifest["hosts"][host] = [str(f.relative_to(input_dir)) for f in files]

    write_text_atomically(output_dir / ASSEMBLY_MANIFEST, json.dumps(manifest, indent=2))  # last: marks the pcaps done
    return manifest
