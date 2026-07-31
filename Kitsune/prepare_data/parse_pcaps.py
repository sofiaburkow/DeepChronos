import os
import subprocess


def get_tshark_path():
    system_path = os.environ['PATH']
    for path in system_path.split(os.pathsep):
        filename = os.path.join(path, 'tshark')
        if os.path.isfile(filename):
            print(f"Found tshark at: {filename}")
            return filename
    
    print("tshark not found in PATH. Please install Wireshark and add tshark to your PATH.")
    return ''


def pcap2csv_with_tshark(tshark, pcap_path, csv_path):
    print('Parsing with tshark...')
    fields = "-e frame.number -e frame.time_epoch -e frame.len -e eth.src -e eth.dst -e ip.src -e ip.dst -e tcp.srcport -e tcp.dstport -e udp.srcport -e udp.dstport -e icmp.type -e icmp.code -e arp.opcode -e arp.src.hw_mac -e arp.src.proto_ipv4 -e arp.dst.hw_mac -e arp.dst.proto_ipv4 -e ipv6.src -e ipv6.dst"
    cmd = (
        f'"{tshark}" -r {pcap_path} '
        f'-T fields {fields} '
        f'-E header=y '
        f'-E separator=, '
        f'-E occurrence=f '
        f'> {csv_path}'
    )
    subprocess.call(cmd,shell=True)
    print("tshark parsing complete. File saved as: "+csv_path)


def parse_pcaps(pcap_path, csv_path):
    # Parse pcap to csv if csv does not exist
    if os.path.isfile(csv_path):
        print(f"CSV file already exists. Ready for processing.")
    elif os.path.isfile(pcap_path):
        print(f"Parsing pcap to csv...")
        tshark = get_tshark_path()
        if os.path.isfile(tshark):
            pcap2csv_with_tshark(tshark, pcap_path, csv_path)  # creates local csv file
        print(f"PCAP file parsed to CSV. Ready for processing.")
    else:
        print("Files: " + pcap_path + " and " + csv_path + " do not exist. Please check the paths.")
        raise Exception()

    num_lines = sum(1 for _ in open(csv_path))
    print(f"Total lines in CSV: {num_lines}")

    print(f"CSV file is ready for processing: {csv_path}")


if __name__ == "__main__":
    # uv run -m Kitsune.prepare_data.parse_pcaps

    dataset = "aitv2"
    scenario = "santos"

    pcap_path = f"data/raw/{dataset}/{scenario}_merged_pcaps/merged_sorted.pcap"
    csv_path = f"data/kitsune/{dataset}/{scenario}/kitsune_features/tshark.csv"
    out_dir = f"data/kitsune/{dataset}/{scenario}/kitsune_features"

    parse_pcaps(pcap_path, csv_path)