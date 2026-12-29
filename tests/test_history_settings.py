"""
The settings of the attack history (docs/history_settings.md, docs/sharper_rules.md): history, history_delay, leak,
phase_by, signs, test_signs.

The history and the logic are compared with slow, plain implementations written here, then checked on the
real scenarios (skipped when they are not built).
"""

import json
from itertools import product

import numpy as np
import pandas as pd
import pytest
import torch

from src.datasets import AITDataset, DARPADataset, WindowBatcher, get_dataset_class
from src.datasets.history import HISTORIES, appeared_before, known_at, phases_seen
from src.models import DEEPCHRONOS_MODELS, import_model
from src.models.deepchronos import LOGICS, PROGRAMS, RULES, build_deepchronos, program_file, query_loss
from src.models.deepchronos.rules import LEAKS, PHASE_BY
from src.run.history_settings import ROWS, study_run
from src.run.train_and_test import main, run_name
from src.utils.settings import PAPER_SETTINGS, get_arguments
from src.utils.trainer import Trainer


END = float("inf")
SIGN_ATTRIBUTES = {
    "ait": ("large_upload", "long_query", "leak_query", "no_size", "big_answer", "vpn_port", "scan", "leak_pair",
            "exploit_pair", "from_victim", "to_victim", "to_attacker"),
    "darpa": ("rsh_port", "no_answer", "long_session", "flood", "from_attacker", "to_attacker", "from_victim",
              "to_victim"),
}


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


def signs_v2(dataset: str, a: dict) -> dict[int, bool]:
    """Phase -> whether the flow has its sign, in plain Python. AIT: 34 is a request to the victim, exploit or cracking."""
    inside = a["home_orig"] and a["home_resp"]
    if dataset == "ait":
        dns = a["udp"] and a["dns_port"]
        return {1: dns and (a["leak_query"] or (a["leak_pair"] and a["no_size"])),
                2: inside and ((a["udp"] and a["vpn_port"]) or a["scan"]),
                3: a["phase2_seen"] and inside and a["tcp"] and a["https_port"] and a["large_upload"],
                4: a["from_victim"] or (a["phase3_seen"] and a["tcp"] and a["to_attacker"]),
                34: a["to_victim"]}
    inbound, outbound = not a["home_orig"] and a["home_resp"], a["home_orig"] and not a["home_resp"]
    sadmind = inbound and a["udp"] and (a["sadmind_port"] or a["non_privileged_port"])
    shell = (a["from_victim"] and a["to_attacker"]) or (outbound and a["rsh_port"])
    on_victim = inbound and a["to_victim"] and (a["long_session"] or not a["telnet_port"])
    return {1: a["icmp"] and (inbound or outbound),
            2: sadmind or (a["phase2_seen"] and outbound and a["icmp"]),
            3: (sadmind and (a["phase3_seen"] or (a["non_privileged_port"] and a["no_answer"])))
            or (a["phase2_seen"] and inbound and a["tcp"] and a["telnet_port"]),
            4: a["tcp"] and (shell or on_victim),
            5: a["phase4_seen"] and a["tcp"] and not inside and a["flood"]}


def certain_v2(dataset: str, a: dict) -> bool:
    """Whether the flow is an attack whatever the LSTM says (signs v2-adds), in plain Python."""
    if dataset == "darpa":
        return a["from_attacker"] or a["to_attacker"]
    return ((a["udp"] and a["dns_port"] and a["leak_query"] and a["leak_pair"])
            or (a["phase3_seen"] and a["tcp"] and a["to_attacker"]) or (a["exploit_pair"] and a["big_answer"]))


def accepted_phases(dataset, logic, leak, phase_by, signs, a: dict) -> set[int]:
    """The phases that a malicious flow may have, in plain Python (one at most, except with phase_by="lstm")."""
    if signs in ("v2", "v2-adds"):
        has = signs_v2(dataset, a)
        if dataset == "ait":
            if has[1]:
                return {1}
            if has.pop(34):
                has.update({3: True, 4: True} if phase_by == "lstm" else {4 if has[4] or a["phase4_seen"] else 3: True})
        found = {p for p, there in has.items() if there}
        return found if phase_by == "lstm" or not found else {max(found)}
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


CASES = [(d, logic, leak, by, "v1" if by == "signs" else None)
         for d, logic, leak, by in product(("ait", "darpa"), LOGICS, LEAKS, PHASE_BY)
         if d == "ait" or (leak == "first" and by != "signs")]
CASES += [(d, "temp", leak, by, signs) for d, leak in (("ait", "anytime"), ("darpa", "first"))
          for by, signs in (("signs", "v2"), ("signs", "v2-adds"), ("lstm", "v2"))]


def combinations(count: int) -> torch.Tensor:
    """[N, count] of 0 and 1: every combination, or 2^14 random ones when there are more."""
    if count <= 14:
        return torch.tensor(list(product((0.0, 1.0), repeat=count)), dtype=torch.float64)
    return torch.randint(0, 2, (2 ** 14, count), generator=torch.Generator().manual_seed(0)).double()


@pytest.mark.parametrize("dataset, logic, leak, phase_by, signs", CASES)
def test_logic_against_plain_python(dataset, logic, leak, phase_by, signs):
    """On the combinations of the attributes that the logic uses."""
    names, phases = attribute_names(dataset), get_dataset_class(dataset).num_attack_phases
    model = build_deepchronos(dataset, logic, input_dim=3, num_classes=phases + 1, attribute_names=names,
                              rules="python", history="network", leak=leak, phase_by=phase_by, signs=signs).double()
    used = model.columns.tolist()
    values = combinations(len(used))
    rows = torch.zeros(len(values), len(names), dtype=torch.float64)
    rows[:, used] = values
    accepted, certain = torch.zeros(len(rows), phases, dtype=torch.float64), torch.zeros(len(rows), dtype=torch.bool)
    for i, row in enumerate(rows.bool().tolist()):
        a = dict(zip(names, row))
        for p in accepted_phases(dataset, logic, leak, phase_by, signs, a):
            accepted[i, p - 1] = 1
        certain[i] = signs == "v2-adds" and certain_v2(dataset, a)
    if phase_by != "lstm":
        assert (accepted.sum(dim=1) <= 1).all()
    assert (accepted.sum(dim=0) > 0).all()          # every phase is the answer somewhere

    generator = torch.Generator().manual_seed(0)
    size = phases + 1 if phase_by == "lstm" else 2
    event = torch.rand(len(rows), size, dtype=torch.float64, generator=generator).softmax(dim=1)
    attack = event[:, 1:].clone()                   # P(malicious), or the probability of every phase
    attack[certain] = 1
    expected = torch.cat([1 - (attack * accepted).sum(dim=1, keepdim=True), attack * accepted], dim=1)
    torch.testing.assert_close(model.classify(event, rows), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("dataset, logic, leak, phase_by, signs", CASES)
def test_the_program_gives_the_answers_of_the_python_rules(dataset, logic, leak, phase_by, signs):
    """The .pl file of every logic: same attributes, probabilities and gradients as rules.py."""
    names, num_classes = attribute_names(dataset), get_dataset_class(dataset).num_attack_phases + 1
    program, python = (build_deepchronos(dataset, logic, input_dim=3, num_classes=num_classes, attribute_names=names,
                                         rules=rules, history="network", leak=leak, phase_by=phase_by,
                                         signs=signs).double() for rules in RULES)
    assert torch.equal(program.columns, python.columns)

    generator = torch.Generator().manual_seed(0)
    used = program.columns.tolist()
    values = combinations(len(used))
    certain = torch.zeros(len(values), len(names), dtype=torch.float64)
    certain[:, used] = values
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
    files = {program_file(d, logic, "network", leak, by, signs) for d, logic, leak, by, signs in CASES}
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

    def build(dataset="ait", logic="temp", **settings):
        return build_deepchronos(dataset, logic, 3, 5 if dataset == "ait" else 6, names,
                                 **{"rules": "python", "history": "network", **settings})
    for wrong, message in [
        ({"history": "label", "leak": "anytime"}, "history of earlier"),
        ({"history": "label", "phase_by": "lstm"}, "history of earlier"), ({"phase_by": "signs", "signs": "v9"}, "v1"),
        ({"signs": "v1"}, "only for"), ({"dataset": "darpa", "leak": "anytime"}, "no leak"),
        ({"phase_by": "lstm", "signs": "v1"}, "only for"), ({"phase_by": "signs", "signs": "v2"}, "leak='anytime'"),
        ({"phase_by": "lstm", "signs": "v2-adds", "leak": "anytime"}, "only for phase_by='signs'$"),
        ({"logic": "temp_context", "phase_by": "signs", "signs": "v2", "leak": "anytime"}, "temp_endtoend"),
        ({"dataset": "darpa", "phase_by": "signs", "signs": "v1"}, "v2"),
        ({"leak": "last"}, "leak must be"), ({"phase_by": "me"}, "phase_by must be"),
    ]:
        with pytest.raises(ValueError, match=message):
            build(**wrong)


@pytest.mark.parametrize("wrong", [
    "--model lstm_multiclass --data_history network", "--data_history_delay 10", "--logic_leak anytime",
    "--logic_phase_by signs", "--data_history network --logic_phase_by signs --logic_signs v9",
    "--dataset darpa --data_history network --logic_leak anytime",
    "--dataset darpa --data_history network --logic_phase_by signs --logic_signs v1",
    "--data_history network --logic_phase_by signs --logic_signs v2",
    "--data_history network --logic_leak anytime --logic_phase_by lstm --logic_signs v1",
    "--model deepchronos_temp_context_endtoend --data_history network --logic_leak anytime --logic_phase_by signs "
    "--logic_signs v2",
    "--data_history network --logic_signs v1", "--data_history network --data_history_delay -1",
    "--model deepchronos_temp_pretrained --data_history network --logic_phase_by lstm",
    "--logic_test_signs v2", "--data_history network --logic_leak anytime --logic_test_signs v2",
    "--data_history network --logic_phase_by signs --logic_test_signs v2",
    "--data_history network --logic_leak anytime --logic_phase_by signs --logic_test_signs v9",
    "--data_history network --logic_leak anytime --logic_phase_by lstm --logic_test_signs v2-adds",
    "--model lstm_multiclass --logic_test_signs v2",
])
def test_wrong_options_are_refused(wrong):
    with pytest.raises(SystemExit):
        get_arguments(["--model", "deepchronos_temp_endtoend", *wrong.split()])


def test_default_signs():
    options = ["--model", "deepchronos_temp_endtoend", "--data_history", "network", "--logic_phase_by", "signs"]
    assert get_arguments(options).signs == "v1"
    assert get_arguments([*options, "--dataset", "darpa"]).signs == "v2"


def test_the_same_signs_at_test_are_the_run_without_the_option():
    options = ["--model", "deepchronos_temp_endtoend", "--data_history", "network", "--logic_leak", "anytime",
               "--logic_phase_by", "signs", "--logic_test_signs"]
    assert get_arguments([*options, "v1"]).test_signs is None
    assert get_arguments([*options, "v2"]).test_signs == "v2"


def test_other_signs_at_test_use_the_network_of_the_trained_run(tmp_path):
    """The run with test_signs trains the other run if it is missing, never again, and only changes the logic."""
    built(DARPADataset, "s1_inside", 10)
    options = ["--dataset", "darpa", "--model", "deepchronos_temp_endtoend", "--data_history", "network",
               "--logic_phase_by", "signs", "--train_epochs", "0", "--train_device", "cpu", "--output_dir", str(tmp_path)]
    main([*options, "--logic_test_signs", "v2-adds"])
    folder = tmp_path / "darpa/s1_inside/main_table/deepchronos_temp_endtoend"
    trained = "deepchronos_temp_endtoend_base_w10_seed123_history-network_by-signs-v2_epochs-0"
    tested = trained.replace("v2_", "v2_test-v2-adds_")
    assert {f.stem for f in (folder / "metrics").iterdir()} == {trained, tested}
    assert [f.stem for f in (folder / "models").iterdir()] == [trained]
    assert json.loads((folder / f"configs/{tested}.json").read_text())["trained_net"].endswith(f"{trained}.pth")

    # A mark on the weights shows that the next runs keep them, also with --output_overwrite
    weights = torch.load(folder / f"models/{trained}.pth")
    weights["network.classifier.2.bias"] += torch.tensor([1.0, -1.0])
    torch.save(weights, folder / f"models/{trained}.pth")
    main([*options, "--logic_test_signs", "v2-adds", "--output_overwrite"])
    after = torch.load(folder / f"models/{trained}.pth")
    assert all(torch.equal(after[key], weights[key]) for key in weights)

    # Its answers are those of these weights with the logic v2-adds
    data = DARPADataset(scenario="s1_inside", split="test", window_size=10, data_mode="deeplog", history="network")
    model = build_deepchronos("darpa", "temp", data.num_features, data.num_classes, data.attribute_names,
                              history="network", phase_by="signs", signs="v2-adds")
    model.load_state_dict(weights)
    answers = Trainer(model, None, None, torch.device("cpu")).predict(
        WindowBatcher(data, 1024, torch.device("cpu"), sampling="sequential"))[1]
    saved = np.load(folder / f"predictions/{tested}.npz")
    assert (saved["y_pred"] == answers).all() and (answers > 0).any()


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


@pytest.mark.parametrize("scenario", AITDataset.VALID_SCENARIOS)
def test_signs_v2_on_every_ait_scenario(scenario):
    """
    They find the phase of nearly every attack flow, except some of the cracking: its first requests look like the
    exploit. Of the benign flows, they accept few as an attack even when the LSTM calls all of them malicious, and
    v2-adds calls few malicious on its own.
    """
    data = built(AITDataset, scenario, 100, label_set="corrected", history="network")
    labels = data.labels.numpy()
    settings = {"leak": "anytime", "phase_by": "signs"}
    phases = perfect_detector(data, signs="v2", **settings)
    correct = [(phases[labels == p] == p).mean() for p in range(1, 5)]
    assert min(correct[:3]) > 0.96 and correct[3] > 0.59

    def answers(signs, malicious):
        model = build_deepchronos("ait", "temp", 3, 5, data.attribute_names, rules="python", history="network",
                                  signs=signs, **settings)
        with torch.no_grad():
            event = torch.tensor([[1 - malicious, malicious]]).expand(len(data), -1)
            return model.classify(event, data.attributes).argmax(dim=1).numpy()

    assert (answers("v2", 1.0)[labels == 0] > 0).mean() < 0.08
    assert (answers("v2", 0.0) == 0).all()
    assert (answers("v2-adds", 0.0)[labels == 0] > 0).mean() < 0.001
    assert (answers("v2-adds", 0.0)[labels == 1] == 1).mean() > 0.8


@pytest.mark.parametrize("scenario", DARPADataset.VALID_SCENARIOS)
def test_signs_v2_of_darpa(scenario):
    data = built(DARPADataset, scenario, 10, history="network")
    labels, phases = data.labels.numpy(), perfect_detector(data, phase_by="signs", signs="v2")
    correct = [(phases[labels == p] == p).mean() for p in range(1, 6)]
    assert min(correct) > 0.95


def attributes_of(cls, flows: pd.DataFrame) -> pd.DataFrame:
    """The attributes for the signs of a few invented flows."""
    data = object.__new__(cls)
    data.flow_meta, data.flow_phases, data.history_delay = flows, flows["phase"].to_numpy(), 0.0
    data._flow_bytes = lambda column: flows[column].to_numpy()
    return pd.DataFrame(data._sign_attributes())


def test_attributes_of_the_ait_signs():
    """The attack of santos in short, with the values that the signs look at."""
    flows = pd.DataFrame([
        # start, source, destination, protocol, port, sent, answered, connections, targets, phase
        (10, "file server", "attacker", "udp", 53, 267, 0, 1, 1, 1),
        (20, "file server", "attacker", "udp", 53, 0, 0, 1, 1, 1),
        (30, "employee", "VPN server", "udp", 1194, 5000, 5000, 1, 1, 0),
        (40, "attacker", "VPN server", "udp", 1194, 9000, 9000, 1, 1, 2),
        (50, "VPN server", "web server", "tcp", 22, 0, 0, 101, 1, 2),
        (51, "VPN server", "mail server", "tcp", 22, 0, 0, 5, 21, 2),
        (60, "VPN server", "web server", "tcp", 443, 506567, 3000, 100, 20, 3),
        (70, "VPN server", "web server", "tcp", 443, 700, 507000, 1, 1, 3),
        (80, "web server", "attacker", "tcp", 9000, 700, 0, 1, 1, 4),
        (90, "employee", "web server", "tcp", 443, 700, 507000, 1, 1, 0),
    ], columns=["start_time", "src_ip", "dst_ip", "proto", "dport", "orig_bytes", "resp_bytes",
                "connections_per_src_60s", "unique_targets_60s", "phase"])
    flows["end_time"] = flows["start_time"]
    a = attributes_of(AITDataset, flows)
    expected = {"large_upload": [6], "long_query": [0, 2, 3, 6, 7, 8, 9], "leak_query": [0, 2, 3, 6, 7, 8, 9],
                "no_size": [1, 4, 5], "big_answer": [7, 9], "vpn_port": [2, 3], "scan": [4, 5], "leak_pair": [1],
                "exploit_pair": [7], "from_victim": [8], "to_victim": [7, 9],
                "to_attacker": [8]}     # the attacker of the leak's end is not known before it enters the VPN
    assert {name: np.flatnonzero(a[name]).tolist() for name in a} == expected
    assert tuple(a) == SIGN_ATTRIBUTES["ait"]


def test_attributes_of_the_darpa_signs():
    flows = pd.DataFrame([
        # start, source, destination, port, sent, answered, connections to dst, from src, local source, local dest, phase
        (10, "attacker", "server", 0, 10, 10, 1, 1, "F", "T", 1),
        (11, "router", "attacker", 8, 0, 0, 1, 1, "T", "F", 1),
        (20, "customer", "server", 23, 300, 900, 1, 1, "F", "T", 0),
        (30, "attacker", "server", 32773, 0, 0, 1, 1, "F", "T", 3),
        (40, "server", "attacker", 514, 80, 50, 1, 1, "T", "F", 4),
        (50, "forged", "target", 4047, 0, 0, 501, 1, "F", "F", 5),
        (51, "target", "forged", 4047, 0, 0, 1, 501, "F", "F", 5),
    ], columns=["start_time", "src_ip", "dst_ip", "dport", "orig_bytes", "resp_bytes", "connections_per_dst_60s",
                "connections_per_src_60s", "local_orig", "local_resp", "phase"])
    flows["end_time"] = flows["start_time"]
    a = attributes_of(DARPADataset, flows)
    expected = {"rsh_port": [4], "no_answer": [1, 3, 5, 6], "long_session": [2], "flood": [5, 6], "from_attacker": [3],
                "to_attacker": [1, 4], "from_victim": [4], "to_victim": []}
    assert {name: np.flatnonzero(a[name]).tolist() for name in a} == expected
    assert tuple(a) == SIGN_ATTRIBUTES["darpa"]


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
