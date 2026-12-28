"""The captures of a sensor host, from an archive on disk or on a web server, to its Zeek log."""

import gzip
import http.server
import shutil
import struct
import subprocess
import threading
import zipfile
from pathlib import Path

import numpy as np
import pytest

from src.datasets.ait import AITDataset
from src.datasets.preprocess import captures
from src.datasets.preprocess.captures import (
    CaptureArchive,
    capture_files_by_host,
    first_packet_time,
    sensor_host,
)
from src.datasets.preprocess.pcap_to_zeek import _join_logs, run_zeek, run_zeek_on_recordings

needs_zeek = pytest.mark.skipif(
    shutil.which("mergecap") is None or shutil.which("zeek") is None, reason="mergecap or zeek not installed"
)


def udp_frame(source_port: int, payload: bytes = b"x") -> bytes:
    udp = struct.pack(">HHHH", source_port, 9999, 8 + len(payload), 0) + payload
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, 20 + len(udp), 0, 0, 64, 17, 0, bytes([10, 0, 0, 1]), bytes([10, 0, 0, 2]))
    return b"\x02" * 12 + b"\x08\x00" + ip + udp


def write_pcap(path, times, source_port=1000):
    """A pcap (microsecond, little endian, Ethernet) with one UDP packet per timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t in times:
            frame = udp_frame(source_port)
            f.write(struct.pack("<IIII", int(t), int(round((t % 1) * 1e6)), len(frame), len(frame)))
            f.write(frame)


# ----------------------------------------------------------------------
# Capture files and their order
# ----------------------------------------------------------------------

def test_first_packet_time(tmp_path):
    write_pcap(tmp_path / "a.pcap", [1642084654.25, 1642084655.0])
    write_pcap(tmp_path / "empty.pcap", [])
    assert first_packet_time(tmp_path / "a.pcap") == pytest.approx(1642084654.25)
    assert first_packet_time(tmp_path / "empty.pcap") == float("inf")


def test_sensor_host_of_a_path():
    assert sensor_host("fox/gather/vpn/logs/suricata/log.pcap.1642334082") == "vpn"
    assert sensor_host("fox/gather/attacker_0/logs/dnsteal/traffic.pcap") == "attacker_0"
    assert sensor_host("fox/gather/vpn/configs/notes.txt") is None
    assert sensor_host("fox/datasets/traffic.pcap") is None
    assert sensor_host("fox/gather/traffic.pcap") is None


def test_captures_ordered_by_first_packet(tmp_path):
    # attacker_0: the capture named first alphabetically starts later (as in AIT santos)
    gather = tmp_path / "santos" / "gather"
    write_pcap(gather / "attacker_0/logs/ait.aecid.attacker.wpdiscuz/traffic.pcap", [200.0, 300.0])
    write_pcap(gather / "attacker_0/logs/dnsteal/traffic.pcap", [100.0, 250.0])
    write_pcap(gather / "vpn/logs/suricata/log.pcap.1642334082", [1642334082.0])
    write_pcap(gather / "vpn/logs/suricata/log.pcap.1642084654", [1642084654.0])
    (gather / "vpn/configs").mkdir(parents=True)
    (gather / "vpn/configs/notes.txt").write_text("not a capture")

    files = capture_files_by_host(tmp_path / "santos")
    assert [p.parent.name for p in files["attacker_0"]] == ["dnsteal", "ait.aecid.attacker.wpdiscuz"]
    assert [p.name for p in files["vpn"]] == ["log.pcap.1642084654", "log.pcap.1642334082"]


# ----------------------------------------------------------------------
# Archives
# ----------------------------------------------------------------------

class RangeHandler(http.server.BaseHTTPRequestHandler):
    """Serves server.content by ranges, like Zenodo. Every fourth answer is cut or refused."""

    def do_GET(self):
        self.server.requests += 1
        first, last = (int(v) for v in self.headers["Range"].removeprefix("bytes=").split("-"))
        content = self.server.content
        data = content[first : last + 1]
        if self.server.unreliable and self.server.requests % 4 == 0:
            self.send_response(503)
            self.end_headers()
            return
        self.send_response(206)
        self.send_header("Content-Range", f"bytes {first}-{first + len(data) - 1}/{len(content)}")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        cut = self.server.unreliable and self.server.requests % 4 == 2
        self.wfile.write(data[: len(data) // 2] if cut else data)

    def log_message(self, *args):
        pass


@pytest.fixture
def archive_path(tmp_path):
    """fox.zip with two hosts; the random bytes make captures of several chunks."""
    rng = np.random.default_rng(0)
    path = tmp_path / "fox.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, start in (("log.pcap.2", 200), ("log.pcap.1", 100)):
            write_pcap(tmp_path / "part", [start])
            z.writestr(f"fox/gather/vpn/logs/{name}", (tmp_path / "part").read_bytes() + rng.bytes(300_000))
        write_pcap(tmp_path / "part", [300])
        stored = zipfile.ZipInfo("fox/gather/mail/logs/traffic.pcap")  # stored, not deflated
        z.writestr(stored, (tmp_path / "part").read_bytes() + rng.bytes(50_000))
        z.writestr("fox/gather/vpn/configs/notes.txt", "not a capture")
    return path


@pytest.fixture
def web_server(archive_path, monkeypatch):
    monkeypatch.setattr(captures, "CHUNK_BYTES", 70_000)
    monkeypatch.setattr(captures, "MAX_WAIT_SECONDS", 0.01)
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
    server.content, server.requests, server.unreliable = archive_path.read_bytes(), 0, False
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.url = f"http://127.0.0.1:{server.server_port}/fox.zip"
    yield server
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("unreliable", [False, True])
def test_remote_captures_equal_the_archive(archive_path, web_server, tmp_path, unreliable):
    web_server.unreliable = unreliable
    remote, local = CaptureArchive(web_server.url), CaptureArchive(archive_path)
    assert set(remote.captures) == {"vpn", "mail"}
    for host in ("vpn", "mail"):
        from_web = remote.extract_captures(host, tmp_path / "web")
        from_disk = local.extract_captures(host, tmp_path / "disk")
        assert [p.read_bytes() for p in from_web] == [p.read_bytes() for p in from_disk]
    assert [p.name for p in remote.extract_captures("vpn", tmp_path / "web")] == ["log.pcap.1", "log.pcap.2"]


def test_complete_captures_are_not_read_again(web_server, tmp_path):
    archive = CaptureArchive(web_server.url)
    first, second = archive.extract_captures("vpn", tmp_path / "web")
    second.unlink()
    changed = first.stat().st_mtime_ns
    archive.extract_captures("vpn", tmp_path / "web")
    assert first.stat().st_mtime_ns == changed and second.exists()


def test_corrupted_download_is_refused(archive_path, web_server, tmp_path):
    archive = CaptureArchive(web_server.url)
    entry = archive.captures["mail"][0]
    content = bytearray(web_server.content)
    content[entry.header_offset + 1000] ^= 1
    web_server.content = bytes(content)
    with pytest.raises(zipfile.BadZipFile):
        archive.extract_captures("mail", tmp_path / "web")
    assert not [p for p in (tmp_path / "web").rglob("*") if p.is_file()]


def test_full_disk_stops_before_the_download(web_server, tmp_path, monkeypatch):
    monkeypatch.setattr(captures, "FREE_SPACE_MARGIN", 1e18)
    with pytest.raises(OSError, match="GB free"):
        CaptureArchive(web_server.url).extract_captures("vpn", tmp_path / "web")


# ----------------------------------------------------------------------
# Zeek
# ----------------------------------------------------------------------

def zeek_rows(path: Path) -> list[list[str]]:
    return [line.split("\t") for line in path.read_text().splitlines() if not line.startswith("#")]


def bare_dataset(folder: Path) -> AITDataset:
    """A dataset with its folders only: nothing is built."""
    dataset = AITDataset.__new__(AITDataset)
    dataset.scenario = "fox"
    dataset.raw_path, dataset.interim_path = folder / "raw", folder / "interim"
    dataset.zeek_dir, dataset.flows_dir = folder / "interim/zeek_logs", folder / "interim/flows"
    return dataset


@needs_zeek
def test_captures_reach_zeek_one_after_the_other(tmp_path):
    # Two captures of the same period: concatenated, not merged by time
    write_pcap(tmp_path / "a.pcap", [100.0, 101.0], source_port=1000)
    write_pcap(tmp_path / "b.pcap", [100.5, 101.5], source_port=2000)
    files = [tmp_path / "a.pcap", tmp_path / "b.pcap"]
    subprocess.run(["mergecap", "-a", "-F", "pcap", "-w", str(tmp_path / "ab.pcap"), *map(str, files)], check=True)
    run_zeek(files, tmp_path, "pipe.log")
    run_zeek(tmp_path / "ab.pcap", tmp_path, "file.log")
    assert zeek_rows(tmp_path / "pipe.log") == zeek_rows(tmp_path / "file.log")
    assert {row[3] for row in zeek_rows(tmp_path / "pipe.log")} == {"1000", "2000"}


@needs_zeek
def test_overlapping_recordings_give_the_same_flows(tmp_path):
    # The same connection (a packet every 10 s) in two recordings. The first one ends hours later
    shared = [1000.0 + 10 * i for i in range(5)]
    write_pcap(tmp_path / "dnsteal/traffic.pcap", [*shared, 9000.0])
    write_pcap(tmp_path / "attack/traffic.pcap", [*shared, 9500.0])
    files = [tmp_path / "dnsteal/traffic.pcap", tmp_path / "attack/traffic.pcap"]

    def flows(log):         # start time and packets
        return sorted((float(row[0]), int(row[16])) for row in zeek_rows(tmp_path / log))

    run_zeek_on_recordings([[file] for file in files], tmp_path, "separate.log")
    assert flows("separate.log") == [(1000.0, 5), (1000.0, 5), (9000.0, 1), (9500.0, 1)]
    uids = [row[1] for row in zeek_rows(tmp_path / "separate.log")]
    assert len(set(uids)) == 4
    header = [line.split("\t")[0] for line in (tmp_path / "separate.log").read_text().splitlines() if line[0] == "#"]
    assert header.count("#fields") == 1

    # One after the other, as in the paper's data: the copy of the connection falls apart
    run_zeek_on_recordings([files], tmp_path, "joined.log")
    run_zeek(files, tmp_path, "paper.log")
    assert zeek_rows(tmp_path / "joined.log") == zeek_rows(tmp_path / "paper.log")
    assert flows("joined.log") != flows("separate.log")


def test_recordings_of_a_host(tmp_path):
    dataset = bare_dataset(tmp_path)
    attacker = [Path("dnsteal/traffic.pcap"), Path("wpdiscuz/traffic.pcap")]
    rotated = [Path("suricata/log.pcap.1"), Path("suricata/log.pcap.2")]
    for scenario in ("fox", "santos"):
        dataset.scenario = scenario
        assert dataset._recordings(attacker) == [attacker]
    dataset.scenario = "harrison"
    assert dataset._recordings(attacker) == [[attacker[0]], [attacker[1]]]
    assert dataset._recordings(rotated) == [rotated]


def test_joined_logs_keep_the_link_between_conn_and_dns(tmp_path):
    for n in (1, 2):
        (tmp_path / f"{n}.log").write_text(f"#fields\tts\tuid\ttunnel_parents\n{n}.0\tC1\tC7,C8\n{n}.5\tC2\t-\n#close\tx\n")
    with gzip.open(tmp_path / "2.log.gz", "wt") as f:       # only the second recording has a dns.log
        f.write("#fields\tts\tuid\tquery\n2.0\tC1\tcheck.example\n#close\tx\n")
    _join_logs({1: tmp_path / "1.log", 2: tmp_path / "2.log"}, tmp_path / "conn.log", open)
    _join_logs({2: tmp_path / "2.log.gz"}, tmp_path / "dns.log.gz", gzip.open)
    assert zeek_rows(tmp_path / "conn.log") == [
        ["1.0", "C1", "C7,C8"], ["1.5", "C2", "-"], ["2.0", "C1_2", "C7_2,C8_2"], ["2.5", "C2_2", "-"]]
    with gzip.open(tmp_path / "dns.log.gz", "rt") as f:
        assert f.read() == "#fields\tts\tuid\tquery\n2.0\tC1_2\tcheck.example\n"


@needs_zeek
def test_zeek_logs_leave_no_captures_behind(web_server, tmp_path, monkeypatch):
    monkeypatch.setattr(AITDataset, "sensor_hosts", ["mail", "vpn"])
    monkeypatch.setitem(AITDataset.download_urls["fox"], "full_zip", web_server.url)
    # Captures without the random bytes, which Zeek could not read
    with zipfile.ZipFile(tmp_path / "small.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for name, port in (("vpn/logs/log.pcap.1", 1000), ("vpn/logs/log.pcap.2", 2000), ("mail/logs/traffic.pcap", 3000)):
            write_pcap(tmp_path / "part", [port], source_port=port)
            z.write(tmp_path / "part", f"fox/gather/{name}")
    web_server.content = (tmp_path / "small.zip").read_bytes()

    dataset = bare_dataset(tmp_path)
    dataset._make_zeek_logs()
    assert {row[3] for row in zeek_rows(dataset._zeek_log("vpn"))} == {"1000", "2000"}
    assert not (tmp_path / "interim/captures").exists()
    assert not list((tmp_path / "interim").rglob("*.pcap*"))

    # Nothing is read again while the logs are there, also when the pipeline version changes
    web_server.requests = 0
    dataset._make_zeek_logs()
    assert web_server.requests == 0


def test_cleanup_keeps_what_a_new_labeling_needs(tmp_path):
    dataset, elsewhere = bare_dataset(tmp_path), tmp_path / "elsewhere"
    for path in ("interim/zeek_logs/log_vpn_conn.log", "interim/flows/vpn_flows.csv", "interim/labeled/vpn.csv",
                 "raw/fox_netflows.zip", "raw/netflows/tcp_complete.csv", "elsewhere/gather/vpn/log.pcap"):
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).touch()
    (tmp_path / "raw/fox").symlink_to(elsewhere)
    dataset._clean_up_intermediate_files()
    left = {str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*") if p.is_file()}
    assert left == {"interim/zeek_logs/log_vpn_conn.log", "raw/fox_netflows.zip", "elsewhere/gather/vpn/log.pcap"}
    assert not (tmp_path / "raw/fox").is_symlink()
