import argparse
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


def run_zeek(pcap_path: Path, output_dir: Path, output_name: str):
    """
    Run Zeek on a PCAP file and store only conn.log
    as <output_name> in output_dir.

    -D sets Zeek's random seeds to zero, so that a run gives the same conn.log every time: the
    connection uids are random otherwise, and so is the order of the connections still open
    at the end of the trace (written last, in hash table order). The rows are the same.
    """

    pcap_path = pcap_path.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[+] Processing {pcap_path.name} with Zeek {'.'.join(map(str, zeek_version()))}")

    with tempfile.TemporaryDirectory() as tmpdir:
        tmpdir_path = Path(tmpdir)

        subprocess.run(
            ["zeek", "-D", "-Cr", str(pcap_path), str(ZEEK_COMPAT_SCRIPT)],
            cwd=tmpdir_path,
            check=True,
        )

        tmp_conn = tmpdir_path / "conn.log"

        if not tmp_conn.exists():
            raise FileNotFoundError(f"conn.log not generated for {pcap_path.name}")

        replace_atomically(output_dir / output_name, lambda dst: shutil.move(tmp_conn, dst))


def process_darpa(raw_dir, zeek_dir):
    full_pcaps = list(raw_dir.glob("LLS_DDOS_*.dump"))
    if full_pcaps:
        run_zeek(
            pcap_path=full_pcaps[0],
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
            pcap_path=pcap,
            output_dir=zeek_dir,
            output_name=f"phase{phase_number}_conn.log",
        )


def process_ait(raw_dir, zeek_dir):
    pcaps = list(raw_dir.glob("log_*.pcap"))
    for pcap in pcaps:
        run_zeek(
            pcap_path=pcap,
            output_dir=zeek_dir,
            output_name=f"{pcap.stem}_conn.log",
        )


def main(dataset: str, scenario: str):
    zeek_dir = Path(f"data/interim/{dataset}/{scenario}/zeek_logs")

    if dataset == "darpa2000":
        raw_dir = Path(f"data/raw/{dataset}/{scenario}")
        if not raw_dir.exists():
            raise FileNotFoundError(f"{raw_dir} does not exist")
        
        process_darpa(raw_dir, zeek_dir)

    elif dataset == "aitv2":
        raw_dir = Path(f"data/raw/{dataset}/{scenario}/pcaps")
        if not raw_dir.exists():
            raise FileNotFoundError(f"{raw_dir} does not exist")
        
        process_ait(raw_dir, zeek_dir)

    else:
        raise ValueError(f"Unsupported dataset: {dataset}")


if __name__ == "__main__":
    # uv run python -m src.flow_processing.pcap_to_zeek --dataset aitv2 --scenario santos

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=str, default="darpa2000")
    parser.add_argument("--scenario", type=str, default="s1_inside")
    args = parser.parse_args()

    main(
        dataset=args.dataset, 
        scenario=args.scenario
    )