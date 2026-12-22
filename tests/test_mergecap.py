"""Assembly of one capture per sensor host (src/datasets/preprocess/mergecap.py)."""

import shutil
import struct
import subprocess

import pytest

from src.datasets.preprocess.mergecap import (
    assemble_host_pcaps,
    assembly_is_current,
    capture_files_by_host,
    first_packet_time,
)


def write_pcap(path, times):
    """A pcap (microsecond, little endian, Ethernet) with one empty frame per timestamp."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for t in times:
            frame = b"\x00" * 14
            f.write(struct.pack("<IIII", int(t), int(round((t % 1) * 1e6)), len(frame), len(frame)))
            f.write(frame)


def test_first_packet_time(tmp_path):
    write_pcap(tmp_path / "a.pcap", [1642084654.25, 1642084655.0])
    write_pcap(tmp_path / "empty.pcap", [])
    assert first_packet_time(tmp_path / "a.pcap") == pytest.approx(1642084654.25)
    assert first_packet_time(tmp_path / "empty.pcap") == float("inf")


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


@pytest.mark.skipif(shutil.which("mergecap") is None, reason="mergecap not installed")
def test_assembly_concatenates(tmp_path):
    gather = tmp_path / "santos" / "gather"
    write_pcap(gather / "attacker_0/logs/b/traffic.pcap", [200.0, 300.0])
    write_pcap(gather / "attacker_0/logs/a/traffic.pcap", [100.0, 250.0])
    out = tmp_path / "pcaps"
    assemble_host_pcaps(tmp_path / "santos", out, hosts=["attacker_0"])
    assert assembly_is_current(out, ["attacker_0"])
    # Concatenated, not merged: 100, 250 (first capture) then 200, 300
    times = subprocess.run(
        ["capinfos", "-a", "-e", "-T", "-r", "-S", str(out / "log_attacker_0.pcap")],
        check=True, capture_output=True, text=True,
    ).stdout.split()
    assert float(times[1]) == pytest.approx(100.0) and float(times[2]) == pytest.approx(300.0)
    packet_times = subprocess.run(
        ["tshark", "-r", str(out / "log_attacker_0.pcap"), "-T", "fields", "-e", "frame.time_epoch"],
        capture_output=True, text=True,
    ).stdout.split() if shutil.which("tshark") else None
    if packet_times:
        assert [round(float(t)) for t in packet_times] == [100, 250, 200, 300]
