
import os
import shutil
import subprocess
from pathlib import Path
from collections import defaultdict

PCAP_SUFFIXES = (
    ".pcap",
    ".pcapng",
    ".cap",
    ".pcap.gz",
    ".pcapng.gz",
    ".cap.gz",
)

def is_capture_file(path: Path) -> bool:
    name = path.name.lower()
    # Match standard suffixes (e.g., file.pcap, file.pcapng)
    if any(name.endswith(s) for s in PCAP_SUFFIXES):
        return True
    # Also match suricata-style names like log.pcap.1642159216
    if ".pcap." in name or ".pcapng." in name or ".cap." in name:
        return True
    return False


def run_mergecap(input_files: list[Path], output_file: Path) -> None:
    """
    Merge captures using Wireshark mergecap.
    """
    mergecap = shutil.which("mergecap")
    if mergecap is None:
        raise RuntimeError(
            "mergecap was not found in PATH. Install Wireshark CLI tools, e.g. "
            "`brew install wireshark` or ensure mergecap is available."
        )

    cmd = [
        mergecap,
        "-F",
        "pcap",
        "-w",
        str(output_file),
        *[str(p) for p in sorted(input_files)],
    ]

    print(f"Running mergecap for {output_file.name}...")
    subprocess.run(cmd, check=True)

def convert_and_copy_pcap_files(input_dir: Path, output_dir: Path):
    """
    Find all capture files under data/raw/aitv2/fox/gather/,
    group by the machine type (folder directly under gather/),
    merge with mergecap, and save to data/raw/aitv2/fox/converted/
    """
    
    # Find all capture files under gather/
    matching_files = []
    for file_path in input_dir.rglob("*"):
        if file_path.is_file() and is_capture_file(file_path):
            # Only include files under a gather/<machine_type>/ structure
            if "gather" in file_path.parts:
                matching_files.append(file_path)
    
    if not matching_files:
        print("No capture files found under gather/")
        return
    
    print(f"Found {len(matching_files)} capture file(s) to process:")
    for file_path in matching_files:
        print(f"  {file_path}")
    
    # Group by machine type (folder directly under gather/)
    files_by_machine = defaultdict(list)
    for file_path in matching_files:
        parts = file_path.parts
        machine_type = None
        for i, part in enumerate(parts):
            if part == "gather" and i + 1 < len(parts):
                machine_type = parts[i + 1]
                break
        if not machine_type:
            print(f"Warning: Could not determine machine type for {file_path}")
            continue
        files_by_machine[machine_type].append(file_path)
    
    # Merge per machine type
    for machine_type, file_list in files_by_machine.items():
        output_filename = f"log_{machine_type}.pcap"
        output_path = output_dir / output_filename
        
        print(f"\nMerging {len(file_list)} file(s) for {machine_type}:")
        for pcap_file in sorted(file_list):
            print(f"  {pcap_file.name}")
        
        try:
            run_mergecap(file_list, output_path)
            print(f"  -> Saved to: {output_filename}")
        except Exception as e:
            print(f"  Error merging files for {machine_type}: {e}")
    
    print(f"\nConverted files saved to: {output_dir}")

if __name__ == "__main__":

    base_dir = Path(__file__).parent
    input_dir = base_dir / "datas" / "ait" / "fox" / "raw" / "fox"
    output_dir = input_dir.parent
    convert_and_copy_pcap_files(input_dir=input_dir, output_dir=output_dir)