from operator import index
import os
import subprocess
import sys
import csv

import numpy as np
import pandas as pd

from .netStat import netStat

from src.flow_processing.FlowMatcher import FlowMatcher


class KitsuneFeatures:

    def __init__(
            self, 
            scenario,
            pcap_path, 
            csv_path, 
            netflows_path, 
            limit=np.inf
        ):

        self.scenario = scenario
        self.pcap_path = pcap_path
        self.csv_path = csv_path
        self.netflows_path = netflows_path

        self.limit = limit
        self.parse_type = None #unknown
        self.curPacketIndx = 0
        self.csvin = None #used for parsing CSV file

        if self.scenario == "santos":
            self.sim_start = pd.Timestamp("2022-01-14 00:00")
            self.sim_end   = pd.Timestamp("2022-01-18 00:00")

        self.__prep__()

        self.matcher = FlowMatcher(netflows_path)

        ### Prep Feature extractor (AfterImage) ###
        maxHost = 100000000000
        maxSess = 100000000000
        self.nstat = netStat(np.nan, maxHost, maxSess)

    
    def _get_tshark_path(self):
        system_path = os.environ['PATH']
        for path in system_path.split(os.pathsep):
            filename = os.path.join(path, 'tshark')
            if os.path.isfile(filename):
                print(f"Found tshark at: {filename}")
                return filename
        
        print("tshark not found in PATH. Please install Wireshark and add tshark to your PATH.")
        return ''


    def __prep__(self):
        # Parse pcap to csv if csv does not exist
        print(f"Parsing pcap to csv for scenario: {self.scenario}...")
        if os.path.isfile(self.csv_path):
            self.parse_type = "csv"
            print(f"CSV file already exists. Ready for processing.")
        elif os.path.isfile(self.pcap_path):
            self.parse_type = "pcap"
            self._tshark = self._get_tshark_path()
            if os.path.isfile(self._tshark):
                self.pcap2csv_with_tshark()  # creates local csv file
            print(f"PCAP file parsed to CSV. Ready for processing.")
        else:
            self.parse_type = None
            print("Files: " + self.pcap_path + " and " + self.csv_path + " do not exist. Please check the paths.")
            raise Exception()

        num_lines = sum(1 for _ in open(self.csv_path))
        print(f"Total lines in CSV: {num_lines}")

        # Trim CSV to simulation period if needed
        print(f"Trimming CSV to simulation period...")
        self.csv_sim_path = f"{self.csv_path[:-4]}_sim.csv"
        if os.path.isfile(self.csv_sim_path):
            print(f"Simulation CSV file already exists: {self.csv_sim_path}. Skipping trimming.")
        else:
            df_full = pd.read_csv(self.csv_path)
            print(f"Total flows: {len(df_full)}")
            
            df_full["time_dt"] = pd.to_datetime(df_full["frame.time_epoch"], unit="s")
            df_sim = df_full[(df_full["time_dt"] >= self.sim_start) & (df_full["time_dt"] <= self.sim_end)]
            print(f"Total flows in simulation period: {len(df_sim)}")

            df_sim.to_csv(self.csv_sim_path, index=False)
            print(f"Trimmed CSV saved to: {self.csv_sim_path}")
        
        num_lines_sim = sum(1 for _ in open(self.csv_sim_path))
        print(f"Total lines in simulation CSV: {num_lines_sim}")

        ### open readers ##
        if self.parse_type == "csv":
            maxInt = sys.maxsize
            decrement = True
            while decrement:
                # decrease the maxInt value by factor 10
                # as long as the OverflowError occurs.
                decrement = False
                try:
                    csv.field_size_limit(maxInt)
                except OverflowError:
                    maxInt = int(maxInt / 10)
                    decrement = True

            self.limit = min(self.limit, num_lines_sim-1)
            self.csvinf = open(self.csv_sim_path, 'rt', encoding="utf8")
            self.csvin = csv.reader(self.csvinf, delimiter=',')
            row = self.csvin.__next__() #move iterator past header

    def pcap2csv_with_tshark(self):
        print('Parsing with tshark...')
        fields = "-e frame.number -e frame.time_epoch -e frame.len -e eth.src -e eth.dst -e ip.src -e ip.dst -e tcp.srcport -e tcp.dstport -e udp.srcport -e udp.dstport -e icmp.type -e icmp.code -e arp.opcode -e arp.src.hw_mac -e arp.src.proto_ipv4 -e arp.dst.hw_mac -e arp.dst.proto_ipv4 -e ipv6.src -e ipv6.dst"
        cmd = (
            f'"{self._tshark}" -r {self.pcap_path} '
            f'-T fields {fields} '
            f'-E header=y '
            f'-E separator=, '
            f'-E occurrence=f '
            f'> {self.csv_path}'
        )
        subprocess.call(cmd,shell=True)
        print("tshark parsing complete. File saved as: "+self.csv_path)

    
    def get_next_vector(self):
        if self.curPacketIndx == self.limit:
            if self.parse_type == 'csv':
                self.csvin.close()
            return [], None

        ### Parse next packet ###
        if self.parse_type == "csv":
            row = self.csvin.__next__()
            IPtype = np.nan
            
            sport = None
            dport = None
            transport = None

            timestamp = row[1]
            framelen = row[2]
            srcIP = ''
            dstIP = ''
            if row[5] != '':  # IPv4
                srcIP = row[5]
                dstIP = row[6]
                IPtype = 0
            elif row[18] != '':  # ipv6
                srcIP = row[18]
                dstIP = row[19]
                IPtype = 1

            srcproto = row[7] + row[
                9]  # UDP or TCP port: the concatenation of the two port strings will will results in an OR "[tcp|udp]"
            dstproto = row[8] + row[10]  # UDP or TCP port
            srcMAC = row[3]
            dstMAC = row[4]
            if srcproto == '':  # it's a L2/L1 level protocol
                if row[13] != '':  # is ARP
                    srcproto = 'arp'
                    dstproto = 'arp'
                    srcIP = row[15]  # src IP (ARP)
                    dstIP = row[17]  # dst IP (ARP)
                    IPtype = 0
                elif row[11] != '':  # is ICMP
                    srcproto = 'icmp'
                    dstproto = 'icmp'
                    IPtype = 0
                elif srcIP + srcproto + dstIP + dstproto == '':  # some other protocol
                    srcIP = row[3]  # src MAC
                    dstIP = row[4]  # dst MAC
            
            # For label matching
            if row[7] != "":           # tcp.srcport
                transport = "tcp"
                sport = int(float(row[7]))
                dport = int(float(row[8]))
            elif row[9] != "":         # udp.srcport
                transport = "udp"
                sport = int(float(row[9]))
                dport = int(float(row[10]))

        else:
            return [], None

        self.curPacketIndx = self.curPacketIndx + 1
        
        if transport is not None:
            match = self.matcher.match_packet(
                srcIP,
                dstIP,
                sport,
                dport,
                float(timestamp),
            )

        else:
            match = None

        label = match["label"] if match else "benign"
        attack_phase = self._label_to_attack_phase(label)

        if attack_phase != 0:
            print(f"Packet {self.curPacketIndx}: {label}")
            print(f"Attack phase: {attack_phase}")

        ### Extract Features
        try:
            return self.nstat.updateGetStats(IPtype, srcMAC, dstMAC, srcIP, srcproto, dstIP, dstproto,
                                                 int(framelen),
                                                 float(timestamp)), attack_phase
        except Exception as e:
            print(e)
            return [], None
        
    def get_num_features(self):
        return len(self.nstat.getNetStatHeaders())
    

    def _label_to_attack_phase(self, label):
        exfil_labels = ['data exfiltration']
        recon_labels = ['dns_brute_force_start', 'host_discover_local', 'host_discover_dmz', 'service_scan', 'wpscan', 'dirb_scan']
        cracking_labels = ['online_cracking']

        # Exploit labels: exact matches and prefix matches
        exact_exploit_labels = ['upload_rce_shell', 'clear']
        exploit_prefixes = (
            "check",
            "list",
            "read",
            "dump",
        )

        if label in exfil_labels:
            return 1
        elif label in recon_labels:
            return 2
        elif label in exact_exploit_labels or label.startswith(exploit_prefixes):
            return 3
        elif label in cracking_labels:
            return 4
        else: # benign or unknown
            return 0

if __name__ == "__main__":
    # uv run python -m Kitsune.KitsuneFeatures

    dataset = "aitv2"
    scenario = "santos"

    pcap_path = f"data/raw/{dataset}/{scenario}_merged_pcaps/merged_sorted.pcap"
    csv_path = f"data/kitsune/{dataset}/{scenario}/kitsune_features/tshark.csv"
    netflows_path = f"data/kitsune/{dataset}/{scenario}/kitsune_features/all_netflows.csv"

    KitsuneFeatures(
        scenario=scenario,
        pcap_path=pcap_path, 
        csv_path=csv_path, 
        netflows_path=netflows_path
    )