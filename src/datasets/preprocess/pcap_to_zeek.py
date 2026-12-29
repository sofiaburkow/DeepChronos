"""Run Zeek on the captures: from packets (.pcap) to a log with one line per connection (conn.log)."""

import gzip
import re
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

from src.utils.locks import replace_atomically


# Script that makes Zeek >= 8.2 produce the conn.log of Zeek 8.0 (the version used to build
# the original datasets). See the script for details.
ZEEK_COMPAT_SCRIPT = Path(__file__).parent / "zeek" / "zeek80_compat.zeek"
MIN_ZEEK_VERSION = (7, 1)  # unknown IP transports (ip_proto column) are logged since 7.1


@lru_cache(maxsize=1)
def zeek_version() -> tuple[int, ...]:
    """The version of the installed Zeek; an error if it is missing or too old."""
    if shutil.which("zeek") is None:
        raise RuntimeError("Zeek not found in PATH, see https://docs.zeek.org/en/current/install.html")
    out = subprocess.run(["zeek", "--version"], capture_output=True, text=True, check=True).stdout
    match = re.search(r"(\d+)\.(\d+)\.(\d+)", out)
    if match is None:
        raise RuntimeError(f"Cannot parse Zeek version from {out!r}")
    version = tuple(int(v) for v in match.groups())
    if version[:2] < MIN_ZEEK_VERSION:
        raise RuntimeError(f"Zeek {out.strip()} is too old, need >= {'.'.join(map(str, MIN_ZEEK_VERSION))}")
    return version


def run_zeek(pcaps: Path | list[Path], output_dir: Path, output_name: str, dns_name: str | None = None):
    """
    Run Zeek on a pcap, or on several read one after the other in the given order, and store
    conn.log as <output_name> in output_dir. With dns_name, dns.log is stored too, compressed.

    Several pcaps reach Zeek through a pipe (mergecap -a), so their concatenation is not written.

    -D sets Zeek's random seeds to zero, so that a run gives the same conn.log every time: the
    connection uids are random otherwise, and so is the order of the connections still open
    at the end of the trace (written last, in hash table order). The rows are the same.
    """
    pcaps = [Path(p).resolve() for p in (pcaps if isinstance(pcaps, list) else [pcaps])]
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    zeek = ["zeek", "-D", "-Cr", str(pcaps[0]) if len(pcaps) == 1 else "-", str(ZEEK_COMPAT_SCRIPT)]

    print(f"[+] {output_name}: Zeek {'.'.join(map(str, zeek_version()))} on {', '.join(p.name for p in pcaps)}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        if len(pcaps) == 1:
            subprocess.run(zeek, cwd=tmpdir_path, check=True)
        else:
            if shutil.which("mergecap") is None:
                raise RuntimeError(
                    "mergecap was not found in PATH. Install the Wireshark CLI tools, e.g. "
                    "`brew install wireshark` or `apt install wireshark-common`."
                )
            concatenate = ["mergecap", "-a", "-F", "pcap", "-w", "-", *map(str, pcaps)]
            with subprocess.Popen(concatenate, stdout=subprocess.PIPE) as source:
                subprocess.run(zeek, cwd=tmpdir_path, check=True, stdin=source.stdout)
            if source.returncode != 0:
                raise subprocess.CalledProcessError(source.returncode, concatenate)

        tmp_conn = tmpdir_path / "conn.log"

        if not tmp_conn.exists():
            raise FileNotFoundError(f"conn.log not generated for {pcaps[0].name}")

        if dns_name is not None and (tmpdir_path / "dns.log").exists():
            def compress(dst):
                with open(tmpdir_path / "dns.log", "rb") as log, gzip.open(dst, "wb") as out:
                    shutil.copyfileobj(log, out)
            replace_atomically(output_dir / dns_name, compress)
        # Last: conn.log marks the pcaps done
        replace_atomically(output_dir / output_name, lambda dst: shutil.move(tmp_conn, dst))


def run_zeek_on_recordings(recordings: list[list[Path]], output_dir: Path, output_name: str, dns_name: str | None = None):
    """
    Run Zeek on each recording (the captures of one tcpdump) on its own and store their logs as one.

    Zeek's clock never goes back. When two recordings overlap in time and are read one after the
    other, the packets of the second one are in the past until the first one ends: Zeek closes
    their connections at once and logs every retransmission as a new flow.
    """
    if len(recordings) == 1:
        return run_zeek(recordings[0], output_dir, output_name, dns_name=dns_name)

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for n, pcaps in enumerate(recordings, start=1):
            run_zeek(pcaps, tmp, f"{n}_conn.log", dns_name=f"{n}_dns.log.gz" if dns_name else None)
        logs = {n: tmp / f"{n}_dns.log.gz" for n in range(1, len(recordings) + 1)}
        logs = {n: log for n, log in logs.items() if log.exists()}
        if logs:
            replace_atomically(output_dir / dns_name, lambda dst: _join_logs(logs, dst, gzip.open))
        # Last: conn.log marks the pcaps done
        logs = {n: tmp / f"{n}_conn.log" for n in range(1, len(recordings) + 1)}
        replace_atomically(output_dir / output_name, lambda dst: _join_logs(logs, dst, open))


def _join_logs(logs: dict[int, Path], destination: Path, open_log):
    """
    The rows of the Zeek logs of each recording (by its number) under one header. Runs with -D give
    the same uids, so those of the second recording get the suffix _2, and so on.
    """
    with open_log(destination, "wt") as out:
        for n, log in logs.items():
            with open_log(log, "rt") as rows:
                for line in rows:
                    if line.startswith("#"):
                        if line.startswith("#fields"):
                            names = line.rstrip("\n").split("\t")[1:]
                            uid_columns = [names.index(name) for name in ("uid", "tunnel_parents") if name in names]
                        if n == min(logs) and not line.startswith("#close"):
                            out.write(line)
                        continue
                    if n > 1:
                        values = line.rstrip("\n").split("\t")
                        for column in uid_columns:
                            if values[column] not in ("-", "(empty)"):
                                values[column] = ",".join(f"{uid}_{n}" for uid in values[column].split(","))
                        line = "\t".join(values) + "\n"
                    out.write(line)


def process_darpa(raw_dir, zeek_dir):
    """Run Zeek on the full capture of DARPA and on the capture of every phase."""
    full_pcaps = list(raw_dir.glob("LLS_DDOS_*.dump"))
    if full_pcaps:
        run_zeek(
            pcaps=full_pcaps[0],
            output_dir=zeek_dir,
            output_name="all_conn.log",
        )
    else:
        print("[!] No full PCAP found")

    phase_pcaps = sorted(raw_dir.glob("phase-*"))
    for pcap in phase_pcaps:
        parts = pcap.name.split("-")
        phase_number = parts[1]
        run_zeek(
            pcaps=pcap,
            output_dir=zeek_dir,
            output_name=f"phase{phase_number}_conn.log",
        )
