"""
DeepChronos on DeepLog: an LSTM that scores a window as benign or malicious, and a logic program
that turns the score and the context of the flow into an attack phase.

    programs/<dataset>_temp.pl            T:   the phase follows from the phases already seen
    programs/<dataset>_temp_context.pl    T+R: ... and the flow must fit the rule of the phase
    rules.py                              the same logic in Python (rules="python")

    window     [B, w, F] -> LSTM + softmax -> P(benign), P(malicious)  \\
                                                                        circuit -> P(class) [B, C]
    attributes [B, A], 0/1 (phases seen, ports, protocol, ...) --------/

The logic is compiled once, when the model is built. The attributes are inputs of the circuit,
like the LSTM's outputs, so a batch of flows with any mix of contexts goes through it at once.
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
from src.models.deepchronos.rules import class_formulas
from src.models.neural.lstm import LSTMClassifier


PROGRAMS = Path(__file__).parent / "programs"
LOGICS = ("temp", "temp_context")
RULES = ("pl", "python")  # where the logic is written: programs/*.pl or rules.py, with the same answers
NETWORK_ATOMS = ("net1(x,benign)", "net1(x,malicious)")  # the order of the LSTM's outputs


def _probabilities(atoms) -> SymTensor:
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
    """

    def __init__(self, circuit: nn.Module, used: list[str], input_dim: int, attribute_names: list[str],
                 hidden_dim: int = 64):
        super().__init__()
        self.network = LSTMClassifier(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=2, with_softmax=True)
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
        """Class probabilities [B, C] from P(benign), P(malicious) [B, 2] and the attributes [B, A]."""
        inputs = torch.cat([event, attributes[:, self.columns]], dim=1)
        return self.circuit(inputs.cpu()).to(event.device)

    def forward(self, windows: torch.Tensor, attributes: torch.Tensor) -> torch.Tensor:
        return self.classify(self.network(windows), attributes)


def query_loss(probabilities: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """-log P(label), averaged over the batch, as DeepProbLog's cross-entropy (with its 1e-12)."""
    return -torch.log(probabilities.gather(1, labels[:, None]) + 1e-12).mean()


def build_deepchronos(dataset: str, logic: str, input_dim: int, num_classes: int,
                      attribute_names: list[str], rules: str = "pl") -> DeepChronos:
    """num_classes: benign and the attack phases. rules: where the logic is written, one of RULES."""
    if logic not in LOGICS:
        raise ValueError(f"Unknown logic {logic!r}, expected one of {LOGICS}")
    if rules == "pl":
        circuit, used = compile_program((PROGRAMS / f"{dataset}_{logic}.pl").read_text(), num_classes)
    elif rules == "python":
        classes = class_formulas(dataset, logic)
        if len(classes) != num_classes:
            raise ValueError(f"rules.py gives {len(classes)} classes for {dataset}, the dataset has {num_classes}")
        circuit, used = compile_formulas(classes)
    else:
        raise ValueError(f"Unknown rules {rules!r}, expected one of {RULES}")
    return DeepChronos(circuit, used, input_dim=input_dim, attribute_names=attribute_names)


__all__ = ["DeepChronos", "LOGICS", "RULES", "build_deepchronos", "compile_program", "query_loss"]
