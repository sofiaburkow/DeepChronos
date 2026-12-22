"""
DeepChronos: the circuit over tensors gives the answers of the original programs.

The original programs (src/deepproblog/models/*.pl) take the context of a flow as arguments, so
each context is solved on its own; DeepLog solves them here with two changes of syntax only. The
comparison with DeepProbLog itself is in test_reference_deepchronos.py.
"""

import re
from itertools import product

import pytest
import torch
from deeplog import Compiler, SymTensor, parse_symbol, reshape, symbol_to_pretty_string, with_structure
from deeplog.grounding.prolog import SimpleGrounder
from deeplog.grounding.prolog.parser import str_to_rules
from deeplog.systems.deepproblog import Solver, compile_to_module

from src.datasets import get_dataset_class
from src.models import DEEPCHRONOS_MODELS, import_model
from src.models.deepchronos import LOGICS, RULES, DeepChronos, build_deepchronos, query_loss
from src.models.deepchronos.formulas import Flow, compile_formulas
from src.utils.variables import PATH_REPO


PROTOCOLS = {"other": 0, "icmp": 1, "tcp": 6, "udp": 17}
PORTS = (0, 22, 23, 53, 80, 111, 443, 1023, 1024, 65535)  # each port of the rules, the bounds of the ranges, others
MALICIOUS = torch.tensor([0.0, 0.2, 0.7, 1.0], dtype=torch.float64)


def original_program(dataset: str, logic: str) -> tuple:
    text = (PATH_REPO / "src" / "deepproblog" / "models" / f"{dataset}_{logic}.pl").read_text()
    text = re.sub(r"\\\+\s*\((.*?)\n\s*\)\.", r"not((\1)).", text, flags=re.S)  # \+ (a, b) -> not((a, b))
    return tuple(str_to_rules(text.replace("t(1.0)::", "")))  # weights that stay at 1


def attribute_names(dataset: str) -> list[str]:
    cls = get_dataset_class(dataset)
    seen = [f"phase{p}_seen" for p in range(1, cls.num_attack_phases)]
    return [*seen, "home_orig", "home_resp", *cls.PROTOCOL_ATTRIBUTES, *cls.PORT_ATTRIBUTES]


def attribute_row(dataset: str, flags, home_orig, home_resp, port, protocol) -> list[float]:
    cls = get_dataset_class(dataset)
    return [*flags, home_orig, home_resp, *(float(protocol == p) for p in cls.PROTOCOL_ATTRIBUTES),
            *(float(first <= port <= last) for first, last in cls.PORT_ATTRIBUTES.values())]


@pytest.mark.parametrize("logic", LOGICS)
@pytest.mark.parametrize("dataset", ["ait", "darpa"])
def test_circuit_gives_the_answers_of_the_original_program(dataset, logic):
    """On every combination of phases seen, direction, protocol and kind of port: probabilities and gradients."""
    phases = get_dataset_class(dataset).num_attack_phases
    classes = ["benign"] + [f"phase{p}" for p in range(1, phases + 1)]
    program = original_program(dataset, logic)
    model = build_deepchronos(dataset, logic, input_dim=3, num_classes=len(classes),
                              attribute_names=attribute_names(dataset)).double()

    contexts = list(product(product((0, 1), repeat=phases - 1), (0, 1), (0, 1), PORTS, PROTOCOLS))
    assert len(contexts) == 2 ** (phases + 1) * len(PORTS) * len(PROTOCOLS)
    p_original = MALICIOUS.clone().requires_grad_()
    answers = {c: torch.zeros(len(MALICIOUS), dtype=torch.float64) for c in classes}
    expected = []
    for flags, home_orig, home_resp, port, protocol in contexts:
        arguments = ",".join(map(str, (*flags, home_orig, home_resp, port, PROTOCOLS[protocol])))
        solution = Solver(SimpleGrounder()).get_result(program, parse_symbol(f"multi_step(x,{arguments},Class)"))
        circuit = reshape(compile_to_module(solution, Compiler()), input=SymTensor(
            [with_structure(parse_symbol(f"net1(x,{z})"), "probability") for z in ("benign", "malicious")]))
        found = dict(zip((symbol_to_pretty_string(atom[-1]) for atom in solution.formulas),
                         circuit(torch.stack([1 - p_original, p_original], dim=1)).unbind(dim=1)))
        assert set(found) <= set(classes)
        expected.append(torch.stack([found.get(c, answers[c]) for c in classes], dim=1))
    expected = torch.stack(expected)  # [contexts, probabilities, classes]

    p = MALICIOUS.repeat(len(contexts)).requires_grad_()
    attributes = torch.tensor([attribute_row(dataset, *c) for c in contexts], dtype=torch.float64)
    actual = model.classify(torch.stack([1 - p, p], dim=1), attributes.repeat_interleave(len(MALICIOUS), dim=0))
    torch.testing.assert_close(actual.view_as(expected), expected, rtol=0, atol=1e-12)
    torch.testing.assert_close(actual.sum(dim=1), torch.ones_like(p), rtol=0, atol=1e-12)

    # d P(class) / d P(malicious): 1 for the phase the context allows, -1 for benign, or 0 for all
    for k, c in enumerate(classes):
        gradient, = torch.autograd.grad(actual[:, k].sum(), p, retain_graph=True)
        reference = (expected[:, 1, k] - expected[:, 0, k]) / (MALICIOUS[1] - MALICIOUS[0])
        torch.testing.assert_close(gradient.view(len(contexts), -1), reference[:, None].expand(-1, len(MALICIOUS)),
                                   rtol=0, atol=1e-9)
    # the cases are not trivial: every class is possible in some context
    assert (actual > 0.5).any(dim=0).all()


@pytest.mark.parametrize("logic", LOGICS)
@pytest.mark.parametrize("dataset", ["ait", "darpa"])
def test_python_rules_give_the_answers_of_the_program(dataset, logic):
    """rules.py and the .pl program: same attributes, probabilities and gradients, for certain and uncertain inputs."""
    names, num_classes = attribute_names(dataset), get_dataset_class(dataset).num_attack_phases + 1
    program, python = (build_deepchronos(dataset, logic, input_dim=3, num_classes=num_classes, attribute_names=names,
                                         rules=rules).double() for rules in RULES)
    assert torch.equal(program.columns, python.columns)

    generator = torch.Generator().manual_seed(0)
    used = program.columns.tolist()
    certain = torch.zeros(2 ** len(used), len(names), dtype=torch.float64)  # every combination of the used attributes
    certain[:, used] = torch.tensor(list(product((0.0, 1.0), repeat=len(used))), dtype=torch.float64)
    for attributes in (certain, torch.rand(2000, len(names), dtype=torch.float64, generator=generator)):
        p = torch.rand(len(attributes), dtype=torch.float64, generator=generator)
        weights = torch.rand(len(attributes), num_classes, dtype=torch.float64, generator=generator)
        results = []
        for model in (program, python):
            event = torch.stack([1 - p, p], dim=1).requires_grad_()
            a = attributes.clone().requires_grad_()
            answers = model.classify(event, a)
            (answers * weights).sum().backward()
            results.append((answers.detach(), event.grad, a.grad))
        for ours, reference in zip(results[1], results[0]):
            torch.testing.assert_close(ours, reference, rtol=0, atol=1e-12)


def test_mistakes_in_python_rules_are_reported():
    flow = Flow()
    with pytest.raises(TypeError, match="&"):
        flow.tcp and flow.home_orig
    circuit, used = compile_formulas([~flow.htttp_port, flow.htttp_port])
    with pytest.raises(ValueError, match="htttp_port"):
        DeepChronos(circuit, used, input_dim=3, attribute_names=attribute_names("ait"))


@pytest.mark.parametrize("rules", RULES)
@pytest.mark.parametrize("model_name", DEEPCHRONOS_MODELS)
def test_registry_builds_every_model_and_saves_only_the_lstm(model_name, rules):
    names = attribute_names("darpa")
    model = import_model(model_name, input_dim=7, num_classes=6, dataset="darpa", attribute_names=names, rules=rules)
    assert all(k.startswith("network.") for k in model.state_dict())
    assert ("tcp" in [names[c] for c in model.columns]) == ("temp_context" in model_name)
    probabilities = model(torch.rand(4, 5, 7), torch.zeros(4, len(names)))
    assert probabilities.shape == (4, 6)
    query_loss(probabilities, torch.tensor([0, 1, 0, 1])).backward()


def test_loss_of_an_answer_the_logic_forbids():
    """P(label) = 0: a constant loss of -log(1e-12), without gradient, as in DeepProbLog."""
    model = build_deepchronos("darpa", "temp", input_dim=7, num_classes=6, attribute_names=attribute_names("darpa"))
    context = torch.zeros(1, len(attribute_names("darpa")))  # no phase seen: only phase 1 is possible
    loss = query_loss(model(torch.rand(1, 5, 7), context), torch.tensor([3]))
    loss.backward()
    assert loss.item() == pytest.approx(27.631, abs=1e-3)
    assert all((p.grad == 0).all() for p in model.parameters())


def test_missing_attribute_is_reported():
    with pytest.raises(ValueError, match="phase1_seen"):
        build_deepchronos("ait", "temp", input_dim=7, num_classes=5, attribute_names=["tcp"])
