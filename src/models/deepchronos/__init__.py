"""
DeepChronos on DeepLog: an LSTM that scores a window as benign or malicious, and a logic program
that turns the score and the context of the flow into an attack phase.

    programs/<dataset>/<scenario>/temp/            T:   the phase follows from the phases already seen
    programs/<dataset>/<scenario>/temp_context/    T+R: ... and the flow must fit the rule of the phase
    rules.py                                       the same logics in Python (rules="python")

Each folder has the logic of the paper (paper.pl) and those with a history of the earlier flows
(history*.pl, one per combination of the logic settings): see programs/README.md.

    window     [B, w, F] -> LSTM + softmax -> P(benign), P(malicious)  \\
                                                                        circuit -> P(class) [B, C]
    attributes [B, A], 0/1 (phases seen, ports, protocol, ...) --------/

The logic is compiled once, when the model is built. The attributes are inputs of the circuit,
like the LSTM's outputs, so a batch of flows with any mix of contexts goes through it at once.

The paper takes the phases seen before a flow from the flow's own label. With a history of the earlier
flows the logic also depends on the settings leak, phase_by and signs (docs/history_settings.md).
With phase_by="lstm", the LSTM scores every phase instead of malicious, and the logic refuses the phases
that do not fit: their probability goes to benign.
"""

from pathlib import Path

import torch
import torch.nn as nn
from deeplog import (
    Compiler, SymTensor, get_all_symbols, parse_symbol, reshape, symbol_to_pretty_string, with_structure,
    without_structure,
)
from deeplog.grounding.prolog import SimpleGrounder
from deeplog.grounding.prolog.parser import str_to_rules
from deeplog.systems.deepproblog import Solver, compile_to_module

from src.models.deepchronos.formulas import compile_formulas
from src.models.deepchronos.rules import check_settings, class_formulas
from src.models.neural.lstm import LSTMClassifier


PROGRAMS = Path(__file__).parent / "programs"
ALL_SCENARIOS = "all_scenarios"  # folder of the programs that every scenario of a dataset shares
LOGICS = ("temp", "temp_context")
RULES = ("pl", "python")  # where the logic is written: programs/ or rules.py, with the same answers
NETWORK_ATOMS = ("net1(x,benign)", "net1(x,malicious)")  # the order of the LSTM's outputs


def program_file(dataset: str, logic: str, history: str = "label", leak: str = "first", phase_by: str = "rules",
                 signs: str = None, scenario: str = None) -> Path:
    """
    The .pl program of a logic: programs/<dataset>/<scenario>/<logic>/<settings>.pl

        ait, temp                                           ait/all_scenarios/temp/paper.pl
        ait, temp, network, leak anytime, signs v1          ait/all_scenarios/temp/history_leak-anytime_by-signs-v1.pl
        ... lstm with signs v2                              ait/all_scenarios/temp/history_leak-anytime_by-lstm-v2.pl

    The histories address, linked and network give other flags, not another logic: they share the program.
    A scenario with a program of its own, in programs/<dataset>/<scenario>/, uses that one instead of all_scenarios/.
    """
    name = "paper" if history == "label" else "history"
    if leak != "first":
        name += f"_leak-{leak}"
    if phase_by != "rules":
        name += f"_by-{phase_by}" + (f"-{signs}" if signs else "")
    own = PROGRAMS / dataset / str(scenario) / logic / f"{name}.pl"
    return own if own.exists() else PROGRAMS / dataset / ALL_SCENARIOS / logic / f"{name}.pl"


def _probabilities(atoms) -> SymTensor:
    """Names of circuit inputs or outputs, marked as probabilities for DeepLog."""
    return SymTensor([with_structure(parse_symbol(atom), "probability") for atom in atoms])


def compile_program(program: str, num_classes: int) -> tuple[nn.Module, list[str]]:
    """
    Compile a logic program into a differentiable circuit.

    Returns the circuit, a module [B, 2 + A] -> [B, C] from the LSTM's two probabilities and the
    attributes of the flow to the probability of each class (benign, phase1, ...), and the names
    of the A attributes.
    """
    answers = Solver(SimpleGrounder()).get_result(tuple(str_to_rules(program)), parse_symbol("multi_step(x,c,Class)"))
    circuit = compile_to_module(answers, Compiler())

    # The program's inputs: the network's outputs and one flow(c,<attribute>) per attribute it uses
    inputs = [symbol_to_pretty_string(without_structure(atom)) for atom in get_all_symbols(circuit.get_input_shape())]
    attributes = sorted(atom.removeprefix("flow(c,").removesuffix(")") for atom in inputs if atom.startswith("flow(c,"))
    unknown = set(inputs) - set(NETWORK_ATOMS) - {f"flow(c,{a})" for a in attributes}
    if unknown:
        raise ValueError(f"The program has inputs that are neither the network nor attributes: {sorted(unknown)}")

    circuit = reshape(
        circuit,
        input=_probabilities([*NETWORK_ATOMS, *(f"flow(c,{a})" for a in attributes)]),
        output=_probabilities(["multi_step(x,c,benign)", *(f"multi_step(x,c,phase{p})" for p in range(1, num_classes))]),
    )
    return circuit, attributes


class DeepChronos(nn.Module):
    """
    Args:
        circuit: the compiled logic, [B, 2 + A] -> [B, C] (compile_program or compile_formulas).
        used: names of the A attributes that the circuit takes.
        input_dim: features per flow.
        attribute_names: columns of the attributes tensor (AttackDataset.attribute_names).
        num_phases: the LSTM scores benign and each of these phases (phase_by="lstm"); None: benign and malicious.
    """

    def __init__(self, circuit: nn.Module, used: list[str], input_dim: int, attribute_names: list[str],
                 hidden_dim: int = 64, num_phases: int = None):
        """Build the LSTM and find the columns of the attributes that the circuit uses."""
        super().__init__()
        self.scores_phases = num_phases is not None
        self.network = LSTMClassifier(input_dim=input_dim, hidden_dim=hidden_dim, with_softmax=True,
                                      output_dim=num_phases + 1 if self.scores_phases else 2)
        # Not registered as a submodule: it has no weights to train or save, and it stays on the CPU
        # when the model moves to the GPU. It is a chain of many small operations, which a GPU
        # starts one by one: on MPS they take 6-12 ms per training step, on the CPU 0-2 ms.
        object.__setattr__(self, "circuit", circuit)
        missing = [name for name in used if name not in attribute_names]
        if missing:
            raise ValueError(f"The dataset has no attributes {missing}, it has {list(attribute_names)}")
        columns = torch.tensor([list(attribute_names).index(name) for name in used])
        self.register_buffer("columns", columns, persistent=False)

    def classify(self, event: torch.Tensor, attributes: torch.Tensor) -> torch.Tensor:
        """
        Class probabilities [B, C] from the LSTM's, P(benign), P(malicious) [B, 2] or, when it scores
        the phases, P(benign), P(phase1), ... [B, C], and from the attributes [B, A].
        """
        if not self.scores_phases:
            return self._solve(event, attributes)
        # The phases exclude each other: P(phase p) is the LSTM's if the logic accepts p, else 0, and
        # the probability of the refused phases goes to benign
        certain = torch.tensor([[0.0, 1.0]], dtype=event.dtype, device=event.device).expand(len(event), -1)
        accepted = self._solve(certain, attributes)[:, 1:]
        benign = event[:, :1] + (event[:, 1:] * (1 - accepted)).sum(dim=1, keepdim=True)
        return torch.cat([benign, event[:, 1:] * accepted], dim=1)

    def _solve(self, event: torch.Tensor, attributes: torch.Tensor) -> torch.Tensor:
        """Run the circuit on P(benign), P(malicious) [B, 2] and the attributes: class probabilities [B, C]."""
        inputs = torch.cat([event, attributes[:, self.columns]], dim=1)
        return self.circuit(inputs.cpu()).to(event.device)

    def forward(self, windows: torch.Tensor, attributes: torch.Tensor) -> torch.Tensor:
        """Class probabilities [B, C] of the windows [B, w, F], whose last flows have the attributes [B, A]."""
        return self.classify(self.network(windows), attributes)


def query_loss(probabilities: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """-log P(label), averaged over the batch, as DeepProbLog's cross-entropy (with its 1e-12)."""
    return -torch.log(probabilities.gather(1, labels[:, None]) + 1e-12).mean()


def joint_loss(lstm_weight: float):
    """
    The loss of the answer after the logic, plus lstm_weight x the loss of the LSTM's own answer.

    A flow that the logic settles by itself, for example a refused one, gives the LSTM no correction through
    the logic: the LSTM may call it malicious and the answer is still right. The second part corrects it on
    every flow (docs/sharper_rules.md).

    Returns loss(model, windows, attributes, labels), for the batch_loss of the Trainer.
    """
    def loss(model: DeepChronos, windows: torch.Tensor, attributes: torch.Tensor, labels: torch.Tensor):
        """The loss of a batch, as described above."""
        event = model.network(windows)
        own = labels if model.scores_phases else (labels > 0).long()
        return query_loss(model.classify(event, attributes), labels) + lstm_weight * query_loss(event, own)

    return loss


def build_deepchronos(dataset: str, logic: str, input_dim: int, num_classes: int,
                      attribute_names: list[str], rules: str = "pl", history: str = "label",
                      leak: str = "first", phase_by: str = "rules", signs: str = None,
                      scenario: str = None) -> DeepChronos:
    """
    A DeepChronos model with random weights and the logic of these settings.

    Args:
        dataset, scenario: whose rules the logic uses.
        logic: "temp" (T) or "temp_context" (T+R).
        input_dim: features per flow.
        num_classes: benign and the attack phases.
        attribute_names: columns of the attributes tensor (AttackDataset.attribute_names).
        rules: where the logic is written, "pl" or "python".
        history, leak, phase_by, signs: see rules.history_phases and docs/history_settings.md.

    Example:
        model = build_deepchronos("ait", "temp", data.num_features, data.num_classes, data.attribute_names,
                                  history="network", leak="anytime", phase_by="signs", signs="v1")
        probabilities = model(windows, attributes)      # [B, 5]: benign, phase1, ..., phase4
    """
    if logic not in LOGICS:
        raise ValueError(f"Unknown logic {logic!r}, expected one of {LOGICS}")
    check_settings(dataset, history, leak, phase_by, signs, logic)
    if rules == "pl":
        program = program_file(dataset, logic, history, leak, phase_by, signs, scenario)
        if not program.exists():
            raise ValueError(f"This logic has no .pl program yet ({program.relative_to(PROGRAMS)}): write it, "
                             "or use rules='python'")
        circuit, used = compile_program(program.read_text(), num_classes)
    elif rules == "python":
        classes = class_formulas(dataset, logic, history, leak, phase_by, signs)
        if len(classes) != num_classes:
            raise ValueError(f"rules.py gives {len(classes)} classes for {dataset}, the dataset has {num_classes}")
        circuit, used = compile_formulas(classes)
    else:
        raise ValueError(f"Unknown rules {rules!r}, expected one of {RULES}")
    return DeepChronos(circuit, used, input_dim=input_dim, attribute_names=attribute_names,
                       num_phases=num_classes - 1 if phase_by == "lstm" else None)


__all__ = ["DeepChronos", "LOGICS", "PROGRAMS", "RULES", "build_deepchronos", "compile_program", "joint_loss",
           "program_file", "query_loss"]
