from collections import defaultdict
import pandas as pd


class FlowMatcher:

    def __init__(self, labels_file, tolerance=0.0):
        """
        Parameters
        ----------
        labels_file : str
            Path to all_netflows.csv

        tolerance : float
            Seconds allowed outside the flow interval.
        """

        self.tolerance = tolerance
        self.flow_index = defaultdict(list)

        self._build_index(labels_file)
    

    @staticmethod
    def canonical_key(src_ip, sport, dst_ip, dport):

        # print(f"src_ip: {src_ip}, sport: {sport}, dst_ip: {dst_ip}, dport: {dport}")
        # print(f"src_ip type: {type(src_ip)}, sport type: {type(sport)}, dst_ip type: {type(dst_ip)}, dport type: {type(dport)}")
        
        left = (src_ip, int(sport))
        right = (dst_ip, int(dport))

        if left <= right:
            return (
                src_ip,
                int(sport),
                dst_ip,
                int(dport)
            )

        return (
            dst_ip,
            int(dport),
            src_ip,
            int(sport)
        )


    def _build_index(self, labels_file):
        print(f"Building flow index from {labels_file}...")

        df = pd.read_csv(labels_file)
        
        for _, flow in df.iterrows():

            key = self.canonical_key(
                flow["src_ip"],
                int(flow["sport"]),
                flow["dst_ip"],
                int(flow["dport"])
            )

            self.flow_index[key].append({
                "start": float(flow["start_time_match"]),
                "end": float(flow["end_time_match"]),
                "label": flow["label"],
                "flow_hash": flow["flow_hash"]
            })

        # Sort candidate flows by start time
        for key in self.flow_index:
            self.flow_index[key].sort(key=lambda x: x["start"])
        
        print(f"Flow index built with {len(self.flow_index)} unique flow keys.")
        

    def match_packet(
        self,
        src_ip,
        dst_ip,
        sport,
        dport,
        timestamp
    ):

        key = self.canonical_key(
            src_ip, 
            sport, 
            dst_ip, 
            dport
        )

        candidates = self.flow_index.get(key, [])

        for flow in candidates:

            if (
                flow["start"] - self.tolerance
                <= timestamp
                <= flow["end"] + self.tolerance
            ):

                return {
                    "label": flow["label"],
                    "flow_hash": flow["flow_hash"],
                    "start": flow["start"],
                    "end": flow["end"]
                }

        return None
    
    
    def from_label_to_attack_phase(self, label):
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