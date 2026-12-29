"""
The attack history of a flow: what is known about the attack when the flow starts.

The history is a table that fills up over time: when an attack flow becomes known, its phase is written in
the table. The phases seen before a flow are then looked up in it. Whose rows a flow looks at (HISTORIES):

    label      no table: the flags come from the flow's own label, as in the paper (AttackDataset._phase_flags)
    address    one row per address: the attack flows from or to the source or the destination of the flow
    linked     as address, and an attack flow also merges the rows of its two addresses: when the attacker
               enters a machine, the machine takes over what the attacker did before under another address
    network    one row for the whole network: every earlier attack flow

An attack flow becomes known `delay` seconds after its start, or at its end if that comes first (known_at).
Here the phases are the true labels of the earlier flows, never the label of the flow itself.
"""

from collections import defaultdict

import numpy as np
import pandas as pd


HISTORIES = ("label", "address", "linked", "network")


def known_at(start: np.ndarray, end: np.ndarray, delay: float) -> np.ndarray:
    """When the label of each flow becomes known. delay: 0 (at its start), seconds, or infinity (at its end)."""
    return np.minimum(end, start + delay) if np.isfinite(delay) else end


def phases_seen(start, known, source, destination, phases, history: str, num_phases: int,
                compromised_after: int = None) -> np.ndarray:
    """
    [n, num_phases] booleans: the phases of the attack flows that were known before each flow started.

    compromised_after: once a flow of this phase is known, the whole network counts as compromised: every
    flow has seen the phases up to this one, whatever its addresses (DARPA, whose last phase has forged ones).
    """
    if history not in HISTORIES[1:]:
        raise ValueError(f"history must be one of {HISTORIES[1:]}, got {history!r}")
    attacks = np.flatnonzero(phases > 0)
    attacks = attacks[np.argsort(known[attacks], kind="stable")]
    bits = np.zeros(len(phases), dtype=np.int64)
    bits[attacks] = 1 << (phases[attacks] - 1)

    if history == "network":
        so_far = np.concatenate([[0], np.bitwise_or.accumulate(bits[attacks])])
        seen = so_far[np.searchsorted(known[attacks], start, side="left")]
    else:
        rows = defaultdict(int)                 # address -> phases, one bit each
        seen = np.zeros(len(phases), dtype=np.int64)
        written = 0
        for i in np.argsort(start, kind="stable"):
            while written < len(attacks) and known[attacks[written]] < start[i]:
                j = attacks[written]
                a, b = source[j], destination[j]
                if history == "linked":
                    rows[a] = rows[b] = rows[a] | rows[b] | bits[j]
                else:
                    rows[a] |= bits[j]
                    rows[b] |= bits[j]
                written += 1
            seen[i] = rows.get(source[i], 0) | rows.get(destination[i], 0)
    if compromised_after is not None:
        moment = known[phases == compromised_after].min(initial=np.inf)
        seen[start > moment] |= (1 << compromised_after) - 1
    return (seen[:, None] >> np.arange(num_phases)) & 1 == 1


def appeared_before(keys: np.ndarray, start: np.ndarray, event_keys: np.ndarray, event_known: np.ndarray) -> np.ndarray:
    """Whether the key of each flow (e.g. its source) is the key of an event known before the flow started."""
    first = pd.Series(event_known, index=event_keys, dtype=float).groupby(level=0).min()
    return pd.Series(keys).map(first).fillna(np.inf).to_numpy(dtype=float) < start
