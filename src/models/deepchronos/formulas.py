"""
Logic written in Python instead of a .pl program, compiled by DeepLog into the same kind of circuit.

    flow = Flow()
    formula = flow.malicious & flow.tcp & ~(flow.http_port | flow.https_port)

`&` is and, `|` is or, `~` is not. Every name after `flow.` is an attribute of the flow
(AttackDataset.attribute_names), except `malicious`, the LSTM's verdict on the window. The
rules themselves are in rules.py.
"""

from dataclasses import dataclass
from functools import reduce
from operator import and_, or_

import torch.nn as nn
from deeplog import (
    Aggregation, Atom, BinaryOp, Compiler, FormulaNode, SymTensor, UnaryOp, parse_symbol, reshape, with_structure,
)


@dataclass(frozen=True)
class Formula:
    """A statement that is true or false: an attribute of the flow, or statements joined by &, | and ~."""

    node: FormulaNode       # the formula in DeepLog
    attributes: frozenset   # the names it uses

    def __and__(self, other):
        """a & b: both are true."""
        return Formula(BinaryOp("and", self.node, other.node), self.attributes | other.attributes)

    def __or__(self, other):
        """a | b: at least one is true."""
        return Formula(BinaryOp("or", self.node, other.node), self.attributes | other.attributes)

    def __invert__(self):
        """~a: a is false."""
        return Formula(UnaryOp("not", self.node), self.attributes)

    def __bool__(self):  # Python calls it for `a and b`, which would silently drop a
        """An error: `and`, `or` and `not` do not build formulas."""
        raise TypeError("Write formulas with &, | and ~, not with and, or and not")


class Flow:
    """The flow that the rules talk about: flow.tcp, flow.home_orig, flow.malicious, flow.seen(1), ..."""

    def __getattr__(self, name: str) -> Formula:
        """The statement that the flow has this attribute."""
        if name.startswith("_"):
            raise AttributeError(name)
        return Formula(Atom(with_structure(("=", (f"V_{name}",), ("true",)), "boolean")), frozenset([name]))

    def seen(self, phase: int) -> Formula:
        """The phase was already seen for the source or the destination of the flow."""
        return getattr(self, f"phase{phase}_seen")


def all_of(formulas) -> Formula:
    """All the formulas are true."""
    return reduce(and_, formulas)


def any_of(formulas) -> Formula:
    """At least one of the formulas is true."""
    return reduce(or_, formulas)


def compile_formulas(classes: list[Formula]) -> tuple[nn.Module, list[str]]:
    """
    The same result as compile_program, from one formula per class (benign, phase1, ...): the
    circuit [B, 2 + A] -> [B, C] and the names of the A attributes that the formulas use.
    """
    attributes = sorted(frozenset().union(*(c.attributes for c in classes)) - {"malicious"})
    names = ["malicious", *attributes]
    variables = tuple((f"V_{name}",) for name in names)
    circuit = Compiler().compile({f"class{k}": Aggregation("expectation", variables, (), c.node)
                                  for k, c in enumerate(classes)})

    def probabilities(atoms):
        return SymTensor([with_structure(parse_symbol(atom), "probability") for atom in atoms])

    # P(benign) is the first input, as in compile_program; the formulas only use P(malicious)
    circuit = reshape(circuit, input=probabilities(["v_benign(true)", *(f"v_{name}(true)" for name in names)]),
                      output=probabilities([f"class{k}" for k in range(len(classes))]))
    return circuit, attributes
