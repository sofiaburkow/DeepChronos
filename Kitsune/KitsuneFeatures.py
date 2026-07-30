import os
import subprocess
import sys
import csv

import numpy as np
import pandas as pd

from .netStat import netStat


class KitsuneFeatures:

    def __init__(
            self, 
            pcap_path, 
            csv_path,  
            limit=np.inf
        ):

        self.pcap_path = pcap_path
        self.csv_path = csv_path

        self.limit = limit
        self.parse_type = None #unknown
        self.curPacketIndx = 0
        self.csvin = None #used for parsing CSV file

        self.__prep__()
        self.__sanity_check__()

        # To keep track of the distribution of attack phases in the dataset
        self.phase_distribution = {
            0: 0,  # benign
            1: 0,  # exfiltration
            2: 0,  # reconnaissance
            3: 0,  # exploitation
            4: 0,  # cracking
        }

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
        print(f"Parsing pcap to csv...")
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

            self.limit = min(self.limit, num_lines-1)
            self.csvinf = open(self.csv_path, 'rt', encoding="utf8")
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


    def __sanity_check__(self):
        if not os.path.isfile(self.csv_path):
            raise FileNotFoundError("CSV file not found")
        
        df = pd.read_csv(self.csv_path)

        # Print label counts
        label_counts = df["label"].value_counts()
        print("Label counts:")
        for label, count in label_counts.items():
            print(f"  {label}: {count:,}")

        # Print phase counts
        phase = df["phase"].value_counts()
        print("Attack phase counts:")
        for phase, count in phase.items():
            print(f"  Phase {phase}: {count:,}")


    def get_next_vector(self):
        if self.curPacketIndx == self.limit:
            if self.parse_type == 'csv':
                self.csvinf.close()
            return [], None

        ### Parse next packet ###
        if self.parse_type == "csv":
            row = self.csvin.__next__()

            label = row[-3]
            phase = row[-2]

            IPtype = np.nan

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

        else:
            return [], None

        self.curPacketIndx = self.curPacketIndx + 1

        self.phase_distribution[int(phase)] += 1
    
        if self.curPacketIndx % 100000 == 0:
            print(f"Phase distribution after {self.curPacketIndx} packets: {self.phase_distribution}")

        ### Extract Features
        try:
            return self.nstat.updateGetStats(IPtype, srcMAC, dstMAC, srcIP, srcproto, dstIP, dstproto,
                                                 int(framelen),
                                                 float(timestamp)), phase
        except Exception as e:
            print(e)
            return [], None
        
        
    def get_num_features(self):
        return len(self.nstat.getNetStatHeaders())
    

if __name__ == "__main__":
    # uv run python -m Kitsune.KitsuneFeatures

    dataset = "aitv2"
    scenario = "santos"
    pcap_path = f"data/raw/{dataset}/{scenario}_merged_pcaps/merged_sorted.pcap"
    csv_path = f"data/kitsune/{dataset}/{scenario}/kitsune_features/tshark_labeled_sim_test.csv"

    KitsuneFeatures(
        pcap_path=pcap_path, 
        csv_path=csv_path, 
    )