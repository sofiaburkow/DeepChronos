# Kitsune Experiments

The following instructions are for running Kitsune with Kitsune features.

## General Information

Our CSV is flow-level, whereas Kitsune is packet-level. Hence, there are considerably more packets than flows. The following table shows the number of packets and flows in each scenario:

Scenario: Santos
Number of packets: 16,349,076
Number of packets in simulation period: 15,024,825
Number of flows: 5,202,951
Number of flows in simulation period: 4,712,609

NB: I further removed duplicate rows when processing the flows, which resulted in 639,597 rows.

Kitsune number of features: 100
DeepChronos number of features: ? (if I remember correctly, ish 53)

## Download and Prepare Dataset

### 1. Download and Extract Dataset

Download the desired AIT-LDS2.0 dataset (e.g., Santos) from https://doi.org/10.5281/zenodo.5789064

Unzip the dataset and place it in `data/raw/aitv2/<dataset_name>` (e.g., `data/raw/aitv2/santos`)

### 2. Process PCAPs

All the servers (webserver, inet-firewall, vpn, ...) have packet captures, usually placed in the `.\<company name>\gather\<server name>\logs\suricata` folder. To prepare the PCAPs for further processing, you need to run the `process_pcaps.sh` script located in the `data/raw/aitv2/<dataset_name>` folder: 

```bash 
./process_pcaps.sh <dataset_name> (e.g., `./process_pcaps.sh santos`). 
```

This script will merge PCAPs originating from the same server and rename them to a standard .pcap format. The merged PCAPs will be placed in the `data/raw/aitv2/<dataset_name>_merged_pcaps` folder.

### 3. Merge and Sort PCAPs

Then, merge all the PCAPs into a single file using the `mergecap` tool, and sort them by timestamp using the `reordercap` tool. Run the following commands in the `data/raw/aitv2/<dataset_name>_merged_pcaps` folder:

```bash
mergecap -w temp.pcap *.pcap
reordercap temp.pcap merged_sorted.pcap
rm temp.pcap
```

Sanity check that the merged and sorted PCAP is correct by running the following command to display the first few packets:

```bash
tshark -r merged_sorted.pcap \
-T fields \
-e frame.number \
-e frame.time_epoch | head
```

### 4. Prepare Netflows

Download the corresponding netflows from https://doi.org/10.5281/zenodo.6610489 and place them in the same folder as the merged PCAPs (e.g.: `.\<company name>\gather\merged_pcaps`). These are used to label the flows extracted from the PCAPs.


## Process and Label PCAPs 

1. **Extract Packet-Level Features**:

The next step is to extract packet-level features from the PCAP files using tshark. This is done by running the `parse_pcaps.py` script, which will generate a CSV file containing packet-level features. The command to run the script is as follows:

```bash
uv run -m Kitsune.prepare_data.parse_pcaps
```

2. **Label Packets**: Use the `label_pcaps.py` script to label the packets in the CSV file based on the flow-level labels. This will produce a labeled CSV file with packet-level features and their corresponding labels. 

Run the following command to label the packets:

```bash
uv run -m Kitsune.prepare_data.label_pcaps
```

Additionally, it trims the dataset to only include packets from the simulation period. You can change the `simulation_start` and `simulation_end` variables in the `label_pcaps.py` script to adjust the simulation period.

## Run Kitsune

1. **Run Kitsune using Kitsune Features**: Run the `kitsune_exp.py` script to train and evaluate Kitsune on the prepared dataset. The command to run the script is as follows:

```bash
uv run -m Kitsune.kitsune_features_experiment
```

Note: based on my own experience, this will take a long time to run when using the full dataset.