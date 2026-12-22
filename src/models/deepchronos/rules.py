"""
The logic of DeepChronos in Python: the same as programs/<dataset>_<logic>.pl.

To change or add rules, edit the list of the dataset below: one rule per attack phase, in order.
`flow.<name>` is an attribute of the last flow of the window; `&` is and, `|` is or, `~` is not
(formulas.py). A new attribute is first added to the dataset (PORT_ATTRIBUTES and
PROTOCOL_ATTRIBUTES in src/datasets).
"""

from src.models.deepchronos.formulas import Flow, Formula, all_of, any_of


def ait(flow: Flow) -> list[Formula]:
    internal = flow.home_orig & flow.home_resp
    return [
        internal & flow.dns_port,                                       # phase 1
        internal & flow.tcp,                                            # phase 2
        internal & flow.https_port,                                     # phase 3
        internal & flow.tcp & (flow.http_port | flow.https_port),       # phase 4
    ]


def darpa(flow: Flow) -> list[Formula]:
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


def next_phase(flow: Flow, phase: int, num_phases: int) -> Formula:
    """The phases before this one were seen, this one and the later ones were not (the last has no flag)."""
    return all_of(flow.seen(p) if p < phase else ~flow.seen(p) for p in range(1, num_phases))


def class_formulas(dataset: str, logic: str) -> list[Formula]:
    """
    When each class is the answer: benign, phase1, phase2, ... At most one phase may be true for
    a flow, otherwise the probabilities of the classes add up to more than 1.
    """
    flow = Flow()
    rules = PHASE_RULES[dataset](flow)
    phases = []
    for phase, rule in enumerate(rules, start=1):
        formula = next_phase(flow, phase, len(rules)) & flow.malicious
        if logic == "temp_context":
            formula = formula & rule
        phases.append(formula)
    return [~any_of(phases), *phases]
