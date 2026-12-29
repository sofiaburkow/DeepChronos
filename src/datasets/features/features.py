"""The flow features: which ones exist, and which groups of them a network can take as input."""

from dataclasses import dataclass

@dataclass
class FeatureSpec:
    """
    The names of all flow features, by kind.

    Attributes:
        flow_features: what Zeek records about the flow itself (bytes, packets, duration, ...).
        behavioral_features: counts over the recent flows of its two addresses.
        port_features: the ports.
        rule_features: what the logic looks at: addresses, ports, protocol and direction.
        metadata_features: position and start time of the flow, never an input of the network.
    """
    flow_features: list[str]
    behavioral_features: list[str]
    port_features: list[str]
    rule_features: list[str]
    metadata_features: list[str]


FEATURES = FeatureSpec(

    flow_features = [
        "proto",
        "service",
        "duration",
        "orig_bytes",
        "resp_bytes",
        "conn_state",
        "local_orig",
        "local_resp",
        "missed_bytes",
        "orig_pkts",
        "resp_pkts",
        "orig_ip_bytes",
        "resp_ip_bytes",
        "ip_proto",
    ],

    behavioral_features = [
        "connections_per_src_60s",
        "unique_targets_60s",
        "unique_dports_60s",
        "syn_failure_ratio_60s",
        "reject_ratio_60s",
        "reset_ratio_60s",
        "connections_per_dst_60s",
        "unique_sources_per_dst_60s",
    ],

    port_features=[
        "sport",
        "dport",
    ],

    rule_features=[
        "src_ip",
        "dst_ip",
        "sport",
        "dport",
        "proto",
        "service",
        "local_orig",
        "local_resp",
    ],

    metadata_features=[
        "orig_index",
        "start_time",
    ],
)

FLOW_ONLY_FEATURES = (
    FEATURES.flow_features
)

BASE_FEATURES = (
    FEATURES.flow_features
    + FEATURES.behavioral_features
)

PORT_AWARE_FEATURES = (
    BASE_FEATURES
    + FEATURES.port_features
)

DPL_FEATURES = (
    FEATURES.rule_features
    + FEATURES.behavioral_features
    + FEATURES.metadata_features
)

# Per-flow attributes kept next to each window for the symbolic part (phase flags, rules).
LOGIC_FEATURES = list(dict.fromkeys(DPL_FEATURES))


class _FeatureGroups:
    """Feature groups for the network input. Names follow the original pipeline."""

    _groups = {
        "flowonly": FLOW_ONLY_FEATURES,
        "base": BASE_FEATURES,
        "portaware": PORT_AWARE_FEATURES,
    }
    _aliases = {"flow_only": "flowonly", "port_aware": "portaware"}

    def canonical(self, name: str) -> str:
        """The name of a group without its aliases: "flow_only" is "flowonly"."""
        name = self._aliases.get(name, name)
        if name not in self._groups:
            raise ValueError(f"Unknown feature group {name!r}, expected one of {list(self._groups)}")
        return name

    def features(self, name: str) -> list[str]:
        """The names of the features in a group."""
        return list(self._groups[self.canonical(name)])


FEATURE_GROUPS = _FeatureGroups()
