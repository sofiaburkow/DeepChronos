"""
The settings of the attack history (docs/history_settings.md): history, history_delay, leak, phase_by.

The history and the logic are compared with slow, plain implementations written here, then checked on the
real scenarios (skipped when they are not built).
"""

from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets import AITDataset, DARPADataset, get_dataset_class
from src.datasets.history import HISTORIES, appeared_before, known_at, phases_seen
from src.models import DEEPCHRONOS_MODELS, import_model
from src.models.deepchronos import LOGICS, PROGRAMS, RULES, build_deepchronos, program_file, query_loss
from src.models.deepchronos.rules import LEAKS, PHASE_BY
from src.run.history_settings import ROWS, study_run
from src.run.train_and_test import run_name
from src.utils.settings import PAPER_SETTINGS, get_arguments


END = float("inf")
SIGN_ATTRIBUTES = {"ait": ("large_upload", "long_query", "leak_pair", "from_victim"), "darpa": ()}


# ----------------------------------------------------------------------
# The history
# ----------------------------------------------------------------------

# The attack on santos in short (phase 0: benign). The attacker has two addresses for the company: its own
# one, and that of the VPN server once it is connected; the connection stays open until 3000.
FLOWS = pd.DataFrame([
    # start, end, source, destination, phase
    (10, 10, "file server", "attacker", 1),
    (100, 100, "employee", "web server", 0),            # before the attack
    (1000, 3000, "attacker", "VPN server", 2),
    (1005, 1005, "VPN server", "web server", 2),        # the attacker's scan, 5 s after it connected
    (1020, 1020, "VPN server", "web server", 2),
    (1100, 1100, "VPN server", "web server", 3),
    (1200, 1200, "web server", "attacker", 4),
    (1300, 1300, "employee", "printer", 0),             # two machines that the attacker never touched
    (4000, 4000, "VPN server", "mail server", 0),
], columns=["start", "end", "source", "destination", "phase"])


def story(history, delay=0.0):
    f = FLOWS
    start, end = f["start"].to_numpy(float), f["end"].to_numpy(float)
    seen = phases_seen(start, known_at(start, end, delay), f["source"].to_numpy(), f["destination"].to_numpy(),
                       f["phase"].to_numpy(), history, num_phases=4)
    return ["".join(str(p + 1) for p in np.flatnonzero(row)) for row in seen]


def test_whose_history():
    #                           leak  before connects scan5s scan20s exploit crack  untouched after
    assert story("address") == ["",   "",    "1",     "2",   "2",    "2",    "123", "",       "23"]
    assert story("linked") ==  ["",   "",    "1",     "12",  "12",   "12",   "123", "",       "123"]
    assert story("network") == ["",   "1",   "1",     "12",  "12",   "12",   "123", "1234",   "1234"]


def test_when_a_flow_enters_the_history():
    # The open connection is known at 1000, 1010 or 3000; the leak reaches the VPN server only through it
    assert story("linked", 10.0)[3:6] == ["", "12", "12"]
    assert story("linked", END)[3:6] == ["", "2", "2"]
    assert story("linked", END)[8] == "1234"


def naive_phases_seen(start, known, source, destination, phases, history, num_phases, compromised_after):
    """For every flow, the table of the history is filled again from scratch."""
    out = np.zeros((len(phases), num_phases), dtype=bool)
    by_time = [j for j in np.argsort(known, kind="stable") if phases[j] > 0]
    for i in range(len(phases)):
        table = {}
        for j in by_time:
            if not known[j] < start[i]:
                continue
            a, b = source[j], destination[j]
            rows = table.setdefault(a, set()), table.setdefault(b, set())
            for row in rows:
                row.add(int(phases[j]))
            if history == "linked":
                together = rows[0] | rows[1]
                table[a], table[b] = set(together), set(together)
        seen = set().union(*table.values()) if history == "network" else (
            table.get(source[i], set()) | table.get(destination[i], set()))
        if compromised_after and any(phases[j] == compromised_after and known[j] < start[i] for j in by_time):
            seen |= set(range(1, compromised_after + 1))
        out[i, [p - 1 for p in seen]] = True
    return out


@pytest.mark.parametrize("compromised_after", [None, 4])
@pytest.mark.parametrize("delay", [0.0, 5.0, END])
@pytest.mark.parametrize("history", HISTORIES[1:])
def test_history_against_a_naive_one(history, delay, compromised_after):
    rng = np.random.default_rng(0)
    for _ in range(5):
        n = 150
        start = rng.integers(0, 60, n).astype(float)        # with equal start times
        end = start + rng.choice([0, 0, 1, 20], n)
        source, destination = rng.integers(0, 12, n).astype(str), rng.integers(0, 12, n).astype(str)
        phases = rng.choice(6, n, p=[0.75, 0.05, 0.05, 0.05, 0.05, 0.05])
        arguments = start, known_at(start, end, delay), source, destination, phases, history, 5, compromised_after
        np.testing.assert_array_equal(phases_seen(*arguments), naive_phases_seen(*arguments))


def test_no_flow_sees_its_own_label():
    rng = np.random.default_rng(1)
    start = np.sort(rng.integers(0, 50, 80)).astype(float)
    source, destination = rng.integers(0, 8, 80).astype(str), rng.integers(0, 8, 80).astype(str)
    phases = rng.choice(5, 80, p=[0.6, 0.1, 0.1, 0.1, 0.1])
    for history in HISTORIES[1:]:
        before = phases_seen(start, start, source, destination, phases, history, 4)
        for i in range(80):
            other = phases.copy()
            other[i] = (phases[i] + 1) % 5
            after = phases_seen(start, start, source, destination, other, history, 4)
            earlier = start <= start[i]     # neither the flow itself nor any flow before it changes
            np.testing.assert_array_equal(after[earlier], before[earlier])


def test_appeared_before():
    keys, start = np.array(["a", "b", "a", "c"]), np.array([1.0, 2.0, 3.0, 4.0])
    seen = appeared_before(keys, start, event_keys=np.array(["a", "a", "b"]), event_known=np.array([9.0, 2.5, 2.0]))
    assert seen.tolist() == [False, False, True, False]     # b: known at 2, not before it
    assert not appeared_before(keys, start, np.array([], dtype=object), np.array([])).any()


# ----------------------------------------------------------------------
# The logic
# ----------------------------------------------------------------------

def attribute_names(dataset: str) -> list[str]:
    cls = get_dataset_class(dataset)
    return [*(f"phase{p}_seen" for p in range(1, cls.num_attack_phases + 1)), "home_orig", "home_resp",
            *cls.PROTOCOL_ATTRIBUTES, *cls.PORT_ATTRIBUTES, *SIGN_ATTRIBUTES[dataset]]


def fits_rule(dataset: str, phase: int, a: dict) -> bool:
    if dataset == "ait":
        inside = a["home_orig"] and a["home_resp"]
        return inside and {1: a["dns_port"], 2: a["tcp"], 3: a["https_port"],
                           4: a["tcp"] and (a["http_port"] or a["https_port"])}[phase]
    inbound, outbound = not a["home_orig"] and a["home_resp"], a["home_orig"] and not a["home_resp"]
    sadmind = inbound and a["udp"] and (a["sadmind_port"] or a["non_privileged_port"])
    telnet = inbound and a["tcp"] and a["telnet_port"]
    return {1: inbound and a["icmp"], 2: sadmind or (outbound and a["icmp"]), 3: sadmind or telnet,
            4: telnet or (a["tcp"] and a["privileged_port"]), 5: not a["home_resp"]}[phase]


def accepted_phases(dataset, logic, leak, phase_by, a: dict) -> set[int]:
    """The phases that a malicious flow may have, in plain Python (one at most, except with phase_by="lstm")."""
    last = get_dataset_class(dataset).num_attack_phases
    sequence = list(range(2 if leak == "anytime" else 1, last + 1))
    seen = [p for p in sequence if a[f"phase{p}_seen"]]
    fits = {p: logic == "temp" or fits_rule(dataset, p, a) for p in range(1, last + 1)}
    in_order = seen == sequence[:len(seen)]
    current = seen[-1] if seen and in_order else None
    following = sequence[len(seen)] if in_order and len(seen) < len(sequence) else None

    if phase_by == "lstm":
        possible = {current, following} - {None} | ({1} if leak == "anytime" else set())
        return {p for p in possible if fits[p]}
    if leak == "anytime" and a["udp"] and a["dns_port"] and (a["long_query"] or a["leak_pair"]):
        return {1} if fits[1] else set()
    if current and following:
        if phase_by == "signs":
            moves_on = {2: not a["dns_port"], 3: a["tcp"] and a["https_port"] and a["large_upload"],
                        4: a["from_victim"]}[following]
        else:
            moves_on = logic == "temp_context" and not fits[current] and fits[following]
        chosen = following if moves_on else current
    else:
        chosen = current or following
    return {chosen} if chosen and fits[chosen] else set()


CASES = [(d, logic, leak, by) for d, logic, leak, by in product(("ait", "darpa"), LOGICS, LEAKS, PHASE_BY)
         if d == "ait" or (leak == "first" and by != "signs")]


@pytest.mark.parametrize("dataset, logic, leak, phase_by", CASES)
def test_logic_against_plain_python(dataset, logic, leak, phase_by):
    """On every combination of the attributes that the logic uses."""
    names, phases = attribute_names(dataset), get_dataset_class(dataset).num_attack_phases
    model = build_deepchronos(dataset, logic, input_dim=3, num_classes=phases + 1, attribute_names=names,
                              rules="python", history="network", leak=leak, phase_by=phase_by,
                              signs="v1" if phase_by == "signs" else None).double()
    used = model.columns.tolist()
    rows = torch.zeros(2 ** len(used), len(names), dtype=torch.float64)
    rows[:, used] = torch.tensor(list(product((0.0, 1.0), repeat=len(used))), dtype=torch.float64)
    accepted = torch.zeros(len(rows), phases, dtype=torch.float64)
    for i, row in enumerate(rows.bool().tolist()):
        for p in accepted_phases(dataset, logic, leak, phase_by, dict(zip(names, row))):
            accepted[i, p - 1] = 1
    if phase_by != "lstm":
        assert (accepted.sum(dim=1) <= 1).all()
    assert (accepted.sum(dim=0) > 0).all()          # every phase is the answer somewhere

    generator = torch.Generator().manual_seed(0)
    size = phases + 1 if phase_by == "lstm" else 2
    event = torch.rand(len(rows), size, dtype=torch.float64, generator=generator).softmax(dim=1)
    attack = event[:, 1:]                           # P(malicious), or the probability of every phase
    expected = torch.cat([1 - (attack * accepted).sum(dim=1, keepdim=True), attack * accepted], dim=1)
    torch.testing.assert_close(model.classify(event, rows), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dataset, logic, leak, phase_by", CASES)
def test_the_program_gives_the_answers_of_the_python_rules(dataset, logic, leak, phase_by):
    """The .pl file of every logic: same attributes, probabilities and gradients as rules.py."""
    names, num_classes = attribute_names(dataset), get_dataset_class(dataset).num_attack_phases + 1
    program, python = (build_deepchronos(dataset, logic, input_dim=3, num_classes=num_classes, attribute_names=names,
                                         rules=rules, history="network", leak=leak, phase_by=phase_by,
                                         signs="v1" if phase_by == "signs" else None).double() for rules in RULES)
    assert torch.equal(program.columns, python.columns)

    generator = torch.Generator().manual_seed(0)
    used = program.columns.tolist()
    certain = torch.zeros(2 ** len(used), len(names), dtype=torch.float64)  # every combination of the used attributes
    certain[:, used] = torch.tensor(list(product((0.0, 1.0), repeat=len(used))), dtype=torch.float64)
    for attributes in (certain, torch.rand(2000, len(names), dtype=torch.float64, generator=generator)):
        size = num_classes if phase_by == "lstm" else 2
        scores = torch.rand(len(attributes), size, dtype=torch.float64, generator=generator).softmax(dim=1)
        weights = torch.rand(len(attributes), num_classes, dtype=torch.float64, generator=generator)
        results = []
        for model in (program, python):
            event, a = scores.clone().requires_grad_(), attributes.clone().requires_grad_()
            answers = model.classify(event, a)
            (answers * weights).sum().backward()
            results.append((answers.detach(), event.grad, a.grad))
        for ours, reference in zip(*results):
            torch.testing.assert_close(ours, reference, rtol=0, atol=1e-12)


def test_every_program_is_the_logic_of_some_settings():
    """One .pl file per logic, none missing and none that no option reaches."""
    files = {program_file(d, logic, "network", leak, by, "v1" if by == "signs" else None)
             for d, logic, leak, by in CASES}
    files |= {program_file(d, logic) for d, logic in product(("ait", "darpa"), LOGICS)}
    assert files == set(PROGRAMS.rglob("*.pl"))
    # a scenario without programs of its own uses those of all the scenarios
    assert program_file("ait", "temp", scenario="fox") == program_file("ait", "temp")
    # the three histories change the flags, not the logic
    assert len({program_file("ait", "temp", history) for history in HISTORIES if history != "label"}) == 1


@pytest.mark.parametrize("phase_by", PHASE_BY)
def test_the_lstm_learns_through_the_logic(phase_by):
    """The loss of a small batch falls, and only the LSTM has weights."""
    torch.manual_seed(0)
    names = attribute_names("ait")
    model = import_model("deepchronos_temp_endtoend", input_dim=6, num_classes=5, dataset="ait", attribute_names=names,
                         rules="python", history="network", phase_by=phase_by, signs="v1" if phase_by == "signs" else None)
    assert all(k.startswith("network.") for k in model.state_dict())
    windows, attributes = torch.rand(32, 5, 6), torch.zeros(32, len(names))
    attributes[:, names.index("phase1_seen")] = 1       # phase 1 was seen: 1 again, or 2
    labels = torch.tensor([0, 1] * 16)
    windows[labels == 1] += 1
    attributes[labels == 1, names.index("dns_port")] = 1
    optimizer, losses = torch.optim.Adam(model.parameters(), lr=0.01), []
    for _ in range(60):
        optimizer.zero_grad()
        loss = query_loss(model(windows, attributes), labels)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < 0.1 < losses[0]
    assert (model(windows, attributes).argmax(dim=1) == labels).all()


# ----------------------------------------------------------------------
# Settings that do not go together, names and options of the runs
# ----------------------------------------------------------------------

def test_wrong_settings_are_refused():
    names = attribute_names("ait")

    def build(dataset="ait", **settings):
        return build_deepchronos(dataset, "temp", 3, 5 if dataset == "ait" else 6, names,
                                 **{"rules": "python", "history": "network", **settings})
    for wrong, message in [
        ({"history": "label", "leak": "anytime"}, "history of earlier"),
        ({"history": "label", "phase_by": "lstm"}, "history of earlier"), ({"phase_by": "signs", "signs": "v9"}, "v1"),
        ({"signs": "v1"}, "only for"), ({"dataset": "darpa", "leak": "anytime"}, "no leak"),
        ({"leak": "last"}, "leak must be"), ({"phase_by": "me"}, "phase_by must be"),
    ]:
        with pytest.raises(ValueError, match=message):
            build(**wrong)


@pytest.mark.parametrize("wrong", [
    "--model lstm_multiclass --data_history network", "--data_history_delay 10", "--logic_leak anytime",
    "--logic_phase_by signs", "--data_history network --logic_phase_by signs --logic_signs v9",
    "--dataset darpa --data_history network --logic_leak anytime",
    "--dataset darpa --data_history network --logic_phase_by signs",
    "--data_history network --logic_signs v1", "--data_history network --data_history_delay -1",
    "--model deepchronos_temp_pretrained --data_history network --logic_phase_by lstm",
])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(SystemExit):
        get_arguments(["--model", "deepchronos_temp_endtoend", *wrong.split()])


def test_the_defaults_are_the_paper():
    for model in DEEPCHRONOS_MODELS:
        args = get_arguments(["--model", model])
        assert args.rules == "pl"
        assert get_arguments(["--model", model, "--data_history", "network"]).rules == "pl"
        assert {name: getattr(args, name) for name in PAPER_SETTINGS} == PAPER_SETTINGS
    assert run_name("m", 100, 1, **PAPER_SETTINGS) == "m_base_w100_seed1"
    assert run_name("m", 100, 1, rules="python", history="network") == "m_base_w100_seed1_history-network_pyrules"


def test_runs_of_the_comparison(tmp_path):
    """The options of every run give the run that the summary looks for, and no two runs share their outputs."""
    paths = set()
    for row in ROWS:
        run = study_run(row, 123, tmp_path)
        args = get_arguments(run.options)
        assert (args.dataset, args.model, args.study) == (row.dataset, row.model, row.study)
        logic = {name: getattr(args, name) for name in PAPER_SETTINGS}
        assert logic == row.settings
        assert run.name == run_name(args.model, args.window_size, args.seed, args.feature_group, args.rules,
                                    args.label_set, **logic)
        paths.add(run.out_dir / run.name)
    assert len(paths) == len(ROWS)


# ----------------------------------------------------------------------
# The real scenarios
# ----------------------------------------------------------------------

def built(cls, scenario, window, **settings):
    if not (cls.DATA_ROOT / cls.data_folder / scenario / "processed" / "flows_meta.pkl").exists():
        pytest.skip("scenario not built")
    return cls(scenario=scenario, split="test", window_size=window, data_mode="deeplog", **settings)


def perfect_detector(data, logic="temp", **settings) -> np.ndarray:
    """The phase that the logic gives to every attack flow when the LSTM recognises all of them."""
    model = build_deepchronos(data.dataset_name, logic, 3, data.num_classes, data.attribute_names, rules="python",
                              history=data.history, **settings)
    certain = torch.tensor([[0.0, 1.0]]).expand(len(data), -1)
    with torch.no_grad():
        phases = model.classify(certain, data.attributes).argmax(dim=1)
    return torch.where(data.labels > 0, phases, 0).numpy()


@pytest.mark.parametrize("scenario", AITDataset.VALID_SCENARIOS)
def test_signs_on_every_ait_scenario(scenario):
    """The signs were chosen on santos only: in the others too, they find the phase of nearly every attack flow."""
    data = built(AITDataset, scenario, 100, label_set="corrected", history="network")
    labels = data.labels.numpy()
    phases = perfect_detector(data, leak="anytime", phase_by="signs", signs="v1")
    correct = [(phases[labels == p] == p).mean() for p in range(1, 5)]
    assert correct[0] > 0.93 and min(correct[1:3]) > 0.999 and correct[3] > 0.6


def test_a_leak_that_comes_last():
    """
    In a normal attack the stolen files leave at the end. Here the leak flows of santos are moved after the attack
    (only their times in memory, no file changes): with the leak first in the order nothing is recognised, since
    recon waits for a leak that has not come; with the leak apart every phase is.
    """
    def recall(**settings):
        data = built(AITDataset, "santos", 100, label_set="corrected", history="network")
        leaks = data.flow_phases == 1
        data.flow_meta = data.flow_meta.copy()
        data.flow_meta.loc[leaks, ["start_time", "end_time"]] += 7 * 24 * 3600
        data.attributes = torch.from_numpy(np.column_stack(list(data._flow_attributes().values())).astype(np.float32))
        labels, phases = data.labels.numpy(), perfect_detector(data, phase_by="signs", signs="v1", **settings)
        return [(phases[labels == p] == p).mean() for p in range(1, 5)]
    first, anytime = recall(leak="first"), recall(leak="anytime")
    assert max(first) < 0.01
    assert min(anytime[:3]) > 0.99 and anytime[3] > 0.85


def test_history_of_santos():
    """The recon flows that the order of the phases accepts: see the table in docs/history_settings.md."""
    def accepted(**settings):
        data = built(AITDataset, "santos", 100, label_set="corrected", **settings)
        seen = {p: data.attributes[:, data.attribute_names.index(f"phase{p}_seen")].bool().numpy() for p in (1, 3, 4)}
        return (seen[1] & ~seen[3] & ~seen[4])[data.labels.numpy() == 2].mean()
    assert accepted(history="address") < 0.1
    assert accepted(history="network") == 1
    assert accepted(history="linked") > 0.999
    assert accepted(history="linked", history_delay=10) > 0.99
    assert 0.2 < accepted(history="linked", history_delay=END) < 0.3


def test_history_keeps_the_other_attributes():
    """Only the phases seen change, and the paper's have no flag of the last phase."""
    paper = built(AITDataset, "santos", 100, label_set="corrected")
    data = built(AITDataset, "santos", 100, label_set="corrected", history="network")
    assert "phase4_seen" not in paper.attribute_names and "phase4_seen" in data.attribute_names
    for column, name in enumerate(paper.attribute_names):
        if not name.endswith("_seen"):
            other = data.attributes[:, data.attribute_names.index(name)]
            assert torch.equal(paper.attributes[:, column], other), name
    assert torch.equal(paper.labels, data.labels)


@pytest.mark.parametrize("history", HISTORIES[1:])
def test_history_of_darpa(history):
    """The flood of the last phase has forged addresses: it is accepted since the network is compromised."""
    data = built(DARPADataset, "s1_inside", 10, history=history)
    labels, phases = data.labels.numpy(), perfect_detector(data, "temp_context")
    assert (phases[labels == 5] == 5).mean() > 0.999
    # At most one flow of the others: an ICMP reply of phase 1 fits the rule of phase 2, not that of phase 1,
    # and the first telnet flow of phase 4 also fits the rule of phase 3
    assert all((phases[labels == p] != p).sum() <= 1 for p in range(1, 5))


def test_wrong_history_of_a_dataset():
    for wrong in ({"history": "pair"}, {"history": "label", "history_delay": 10}, {"history": "linked", "history_delay": -1}):
        with pytest.raises(ValueError, match="history"):
            AITDataset(scenario="santos", window_size=100, **wrong)
