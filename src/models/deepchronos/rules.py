"""
The logic of DeepChronos in Python: the same as the programs in programs/, one .pl file per logic. A change
here also goes in the .pl files, and the other way round: the tests compare the two.

To change or add rules, edit the list of the dataset below: one rule per attack phase, in order.
`flow.<name>` is an attribute of the last flow of the window; `&` is and, `|` is or, `~` is not
(formulas.py). A new attribute is first added to the dataset (PORT_ATTRIBUTES, PROTOCOL_ATTRIBUTES
and _sign_attributes in src/datasets).

Two groups of functions (docs/history_settings.md explains the settings with examples):

    paper_phases      the paper: the flags of a flow come from its own label, so exactly one phase is next
    history_phases    the flags come from the earlier flows. A flow can then belong to the current phase
                      again or start the next one, and `phase_by` says how to choose
"""

from src.models.deepchronos.formulas import Flow, Formula, all_of, any_of


def ait(flow: Flow) -> list[Formula]:
    """The rules of AIT: what a flow of each phase looks like (leak, recon, exploit, cracking)."""
    internal = flow.home_orig & flow.home_resp
    return [
        internal & flow.dns_port,                                       # phase 1
        internal & flow.tcp,                                            # phase 2
        internal & flow.https_port,                                     # phase 3
        internal & flow.tcp & (flow.http_port | flow.https_port),       # phase 4
    ]


def darpa(flow: Flow) -> list[Formula]:
    """The rules of DARPA: what a flow of each phase looks like (sweep, probe, break-in, install, DDoS)."""
    inbound = ~flow.home_orig & flow.home_resp
    outbound = flow.home_orig & ~flow.home_resp
    icmp_request = inbound & flow.icmp
    icmp_response = outbound & flow.icmp
    sadmind_request = inbound & flow.udp & (flow.sadmind_port | flow.non_privileged_port)
    telnet_request = inbound & flow.tcp & flow.telnet_port
    privileged_action = flow.tcp & flow.privileged_port
    return [
        icmp_request,                                                   # phase 1
        sadmind_request | icmp_response,                                # phase 2
        sadmind_request | telnet_request,                               # phase 3
        telnet_request | privileged_action,                             # phase 4
        ~flow.home_resp,                                                # phase 5
    ]


PHASE_RULES = {"ait": ait, "darpa": darpa}


# ----------------------------------------------------------------------
# Signs that the attack moves on to a phase. To try others: write a function like ait_v1, add its name to SIGNS.
# ----------------------------------------------------------------------

def ait_v1(flow: Flow) -> dict[int, Formula]:
    """Phase -> what a malicious flow looks like when it is the first of that phase."""
    return {
        2: ~flow.dns_port,                                              # recon: an attack flow that is not DNS
        3: flow.tcp & flow.https_port & flow.large_upload,              # exploit: a large upload to a web server
        4: flow.from_victim,                                            # cracking: the hacked server opens a connection
    }


SIGNS = {"ait": {"v1": ait_v1}, "darpa": {}}


def ait_leak(flow: Flow) -> Formula:
    """A malicious flow of the leak, when the leak is not a phase of the sequence (leak="anytime")."""
    return flow.udp & flow.dns_port & (flow.long_query | flow.leak_pair)


LEAK = {"ait": ait_leak}        # the datasets whose phase 1 is a leak that can come at any time

LEAKS = ("first", "anytime")
PHASE_BY = ("rules", "signs", "lstm")


# ----------------------------------------------------------------------
# The paper
# ----------------------------------------------------------------------

def next_phase(flow: Flow, phase: int, num_phases: int) -> Formula:
    """The phases before this one were seen, this one and the later ones were not (the last has no flag)."""
    return all_of(flow.seen(p) if p < phase else ~flow.seen(p) for p in range(1, num_phases))


def paper_phases(dataset: str, logic: str) -> list[Formula]:
    """
    The logic of the paper: a malicious flow is of the phase that comes next after those already
    seen; with "temp_context" (T+R) it must also fit the rule of that phase.

    Returns:
        One formula per attack phase, in order. A flow that fits none of them is benign.
    """
    flow = Flow()
    rules = PHASE_RULES[dataset](flow)
    phases = []
    for phase, rule in enumerate(rules, start=1):
        formula = next_phase(flow, phase, len(rules)) & flow.malicious
        if logic == "temp_context":
            formula = formula & rule
        phases.append(formula)
    return phases


# ----------------------------------------------------------------------
# Flags from the earlier flows
# ----------------------------------------------------------------------

def reached(flow: Flow, sequence: list[int], k: int) -> Formula:
    """The attack is at the k-th phase of the sequence: the first k phases were seen, the later ones were not."""
    return all_of(flow.seen(p) if i < k else ~flow.seen(p) for i, p in enumerate(sequence))


def history_phases(dataset: str, logic: str, leak: str, phase_by: str, signs: str = None) -> list[Formula]:
    """
    When the attack is at phase p, a malicious flow is of phase p again or of phase p + 1:

        rules    p if it fits the rule of p, otherwise p + 1 if it fits the rule of p + 1. With the logic T,
                 which has no rules, always p: the next phase starts only once a flow of it is in the history
        signs    p + 1 if the flow has the sign of p + 1, otherwise p
        lstm     the LSTM gives the phase, and the logic refuses it if it is neither p nor p + 1

    leak="first": the leak is phase 1, before the others. "anytime": the sequence starts at phase 2, and the
    leak, recognised by LEAK, can come at any time. With the logic T+R the phase must also fit its rule.
    """
    flow = Flow()
    rules = dict(enumerate(PHASE_RULES[dataset](flow), start=1))
    sequence = [p for p in rules if not (leak == "anytime" and p == 1)]

    moves_on = {}       # phase p -> when a malicious flow at phase p already starts the next one
    for p, following in zip(sequence, sequence[1:]):
        if phase_by == "signs":
            moves_on[p] = SIGNS[dataset][signs](flow)[following]
        elif phase_by == "rules" and logic == "temp_context":
            moves_on[p] = ~rules[p] & rules[following]

    phases = {}
    for k, p in enumerate(sequence):
        previous = sequence[k - 1] if k else None
        before, at = reached(flow, sequence, k), reached(flow, sequence, k + 1)
        if phase_by == "lstm":
            ways = [at, before]
        else:
            ways = [at & ~moves_on[p] if p in moves_on else at]
            if previous is None:
                ways.append(before)
            elif previous in moves_on:
                ways.append(before & moves_on[previous])
        phases[p] = any_of(ways) & flow.malicious
    if leak == "anytime":
        if phase_by == "lstm":
            phases[1] = flow.malicious
        else:
            is_leak = LEAK[dataset](flow)
            phases = {p: formula & ~is_leak for p, formula in phases.items()}
            phases[1] = is_leak & flow.malicious
    if logic == "temp_context":
        phases = {p: formula & rules[p] for p, formula in phases.items()}
    return [phases[p] for p in sorted(phases)]


def check_settings(dataset: str, history: str = "label", leak: str = "first", phase_by: str = "rules",
                   signs: str = None):
    """Raise ValueError for settings that do not go together, or that the dataset does not have."""
    if leak not in LEAKS:
        raise ValueError(f"leak must be one of {LEAKS}, got {leak!r}")
    if phase_by not in PHASE_BY:
        raise ValueError(f"phase_by must be one of {PHASE_BY}, got {phase_by!r}")
    if history == "label" and (leak, phase_by) != ("first", "rules"):
        raise ValueError("leak='anytime' and phase_by='signs' or 'lstm' need a history of earlier flows: "
                         "history='address', 'linked' or 'network'")
    if leak == "anytime" and dataset not in LEAK:
        raise ValueError(f"{dataset} has no leak that could come at any time")
    if phase_by == "signs" and signs not in SIGNS[dataset]:
        raise ValueError(f"{dataset} has no signs {signs!r}, only {list(SIGNS[dataset])}" if SIGNS[dataset] else
                         f"{dataset} has no signs yet (SIGNS in src/models/deepchronos/rules.py)")
    if phase_by != "signs" and signs is not None:
        raise ValueError("signs is only for phase_by='signs'")


def class_formulas(dataset: str, logic: str, history: str = "label", leak: str = "first", phase_by: str = "rules",
                   signs: str = None) -> list[Formula]:
    """
    When each class is the answer: benign, phase1, phase2, ... At most one phase may be true for
    a flow, otherwise the probabilities of the classes add up to more than 1. The exception is
    phase_by="lstm", where they are the phases that the logic accepts (see DeepChronos.classify).
    """
    check_settings(dataset, history, leak, phase_by, signs)
    if history == "label":
        phases = paper_phases(dataset, logic)
    else:
        phases = history_phases(dataset, logic, leak, phase_by, signs)
    return [~any_of(phases), *phases]
