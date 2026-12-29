"""
DeepChronos in miniature, solved and trained by DeepProbLog and by DeepLog.

An attack has two phases, recon and then exploit. A network says whether a flow is malicious; the
logic turns that into a phase, from whether recon was already seen (Seen) and the destination port:

    Seen = 0              malicious means recon
    Seen = 1, port 443    malicious means exploit
    Seen = 1, other port  no phase is possible: the flow is benign, whatever the network says

The script checks that both engines give the same (1) probabilities, (2) loss and gradients and
(3) weights after training from the same start on the same batches. Run it with:

    uv run --no-project --python 3.12 --with pydeeplog==5.3.2 --with deepproblog==2.0.6 \
        --with torch==2.9.1 --with "numpy<2.3" python examples/deeplog_toy.py
"""

import copy
import tempfile
from pathlib import Path

import torch
from deeplog import Compiler, SymTensor, parse_symbol, reshape, symbol_to_pretty_string, with_structure
from deeplog.grounding.prolog import SimpleGrounder
from deeplog.grounding.prolog.parser import str_to_rules
from deeplog.systems.deepproblog import Solver, compile_to_module
from deepproblog.engines import ExactEngine
from deepproblog.model import Model
from deepproblog.network import Network
from deepproblog.query import Query
from deepproblog.train import TrainObject
from problog.logic import Constant, Term

CLASSES = ["benign", "recon", "exploit"]
# What the two columns of the network's output mean, in the terms of the program below
NET_OUTPUT = SymTensor([with_structure(parse_symbol(f"net(x,{z})"), "probability") for z in ("benign", "malicious")])

PROGRAM = r"""
nn(net, [X], Z, [benign, malicious]) :: event(X, Z).

phase(recon).
phase(exploit).

next_phase(Seen, recon)   :- Seen = 0.
next_phase(Seen, exploit) :- Seen = 1.

port_ok(Port, recon).
port_ok(Port, exploit) :- Port = 443.

detect(X, Seen, Port, Phase) :-
    next_phase(Seen, Phase),
    port_ok(Port, Phase),
    event(X, malicious).

detect(X, Seen, Port, benign) :-
    \+ (phase(Phase), detect(X, Seen, Port, Phase)).
"""


# ----------------------------------------------------------------------------------------------
# DeepProbLog: one query per flow, grounded and evaluated one by one
# ----------------------------------------------------------------------------------------------

class DeepProbLogDetector:
    """The toy model in DeepProbLog, the engine of the paper's original code."""
    def __init__(self, net, lr):
        """Load the program with the network net, trained by Adam with learning rate lr."""
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "toy.pl"
            path.write_text(PROGRAM)
            network = Network(net, "net", batching=True)
            network.optimizer = torch.optim.Adam(net.parameters(), lr=lr)
            self.model = Model(str(path), [network])
        self.model.set_engine(ExactEngine(self.model), cache=True)
        self.trainer = TrainObject(self.model)

    def query(self, i, seen, port, label):
        """The question whether flow i, in the context (seen, port), has this label."""
        x = Term("X")
        term = Term("detect", x, Constant(seen), Constant(port), label)
        return Query(term, {x: Term("tensor", Term("flows", Constant(i)))})

    def probabilities(self, x, contexts):
        """Probability of every class for every flow [n, 3], one query per flow."""
        self.model.add_tensor_source("flows", {(Constant(i),): row for i, row in enumerate(x)})
        self.model.eval()
        out = torch.zeros(len(x), len(CLASSES))
        for i, (seen, port) in enumerate(contexts):
            question = self.query(i, seen, port, Term("benign")).variable_output()  # any label
            result = self.model.solve([question])[0].result
            for answer, p in result.items():
                out[i, CLASSES.index(str(answer.args[-1]))] = float(p)
        return out

    def loss_backward(self, x, contexts, labels):
        """DeepProbLog's own training step, without the update."""
        self.model.add_tensor_source("flows", {(Constant(i),): row for i, row in enumerate(x)})
        self.model.train()
        self.model.optimizer.zero_grad()
        batch = [self.query(i, *c, Term(CLASSES[y])) for i, (c, y) in enumerate(zip(contexts, labels))]
        return self.trainer.get_loss(batch, self.model.solver.semiring.cross_entropy)

    def step(self):
        """Update the network with the gradients of loss_backward."""
        self.model.optimizer.step()


# ----------------------------------------------------------------------------------------------
# DeepLog: the program becomes a PyTorch module per context, evaluated on a batch of flows
# ----------------------------------------------------------------------------------------------

class DeepLogDetector(torch.nn.Module):
    """The same toy model in DeepLog, the engine that this repository uses."""
    def __init__(self, net, lr):
        """Read the rules; their circuits are compiled when a context first appears."""
        super().__init__()
        self.net = net
        # The only change to the program: DeepLog writes negation as not(...) instead of \+
        self.rules = tuple(str_to_rules(PROGRAM.replace(r"\+ (phase(Phase), detect(X, Seen, Port, Phase))",
                                                        "not((phase(Phase), detect(X, Seen, Port, Phase)))")))
        self.circuits = {}
        self.optimizer = torch.optim.Adam(net.parameters(), lr=lr)

    def circuit(self, context):
        """The compiled logic of one (Seen, Port): the network's output in, a column per answer out."""
        if context not in self.circuits:
            seen, port = context
            proofs = Solver(SimpleGrounder()).get_result(self.rules, parse_symbol(f"detect(x,{seen},{port},Label)"))
            columns = [CLASSES.index(symbol_to_pretty_string(answer[-1])) for answer in proofs.formulas]
            module = reshape(compile_to_module(proofs, Compiler()), input=NET_OUTPUT)
            self.circuits[context] = module, torch.tensor(columns)
        return self.circuits[context]

    def forward(self, x, contexts):
        """Probability of every class for every flow [n, 3], the whole batch at once."""
        event = self.net(x)  # the network runs once per batch
        answers = torch.zeros(len(x), len(CLASSES), dtype=x.dtype)
        for context in dict.fromkeys(contexts):  # then the logic, once per context
            module, columns = self.circuit(context)
            flows = torch.tensor([i for i, c in enumerate(contexts) if c == context])
            answers = answers.index_put((flows[:, None], columns), module(event[flows]).to(x.dtype))
        return answers

    def probabilities(self, x, contexts):
        """The same as forward, without keeping what a gradient needs."""
        with torch.no_grad():
            return self(x, contexts)

    def loss_backward(self, x, contexts, labels):
        """Loss of a batch and its gradients, without the update."""
        self.optimizer.zero_grad()
        p = self(x, contexts)[torch.arange(len(x)), torch.tensor(labels)]
        loss = -torch.log(p + 1e-12).mean()  # DeepProbLog's cross-entropy
        loss.backward()
        return float(loss.detach())

    def step(self):
        """Update the network with the gradients of loss_backward."""
        self.optimizer.step()


# ----------------------------------------------------------------------------------------------

def make_flows(n):
    """Random flows: malicious when the features sum above 0, which the network must learn."""
    x = torch.randn(n, 4)
    contexts = [[(0, 80), (0, 443), (1, 443), (1, 80)][k] for k in torch.randint(0, 4, (n,)).tolist()]
    phase = {(0, 80): 1, (0, 443): 1, (1, 443): 2, (1, 80): 0}
    labels = [phase[c] if attack else 0 for c, attack in zip(contexts, (x.sum(1) > 0).tolist())]
    return x, contexts, labels


def gap(a, b):
    """The largest difference between two lists of tensors."""
    return max(float((p - q).abs().max()) for p, q in zip(a, b))


def main(steps=150, batch=16):
    """Compare the two engines: probabilities, gradients, and weights after training."""
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    net = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.Tanh(), torch.nn.Linear(8, 2), torch.nn.Softmax(dim=1))
    engines = {"DeepProbLog": DeepProbLogDetector(copy.deepcopy(net), 0.02), "DeepLog": DeepLogDetector(copy.deepcopy(net), 0.02)}
    old, new = engines.values()
    old_net, new_net = old.model.networks["net"].network_module, new.net

    print("1. Probabilities of four flows (untrained network)")
    x, contexts = torch.randn(4, 4), [(0, 80), (0, 443), (1, 443), (1, 80)]
    p_malicious = net(x)[:, 1].tolist()
    answers = {name: engine.probabilities(x, contexts) for name, engine in engines.items()}
    print(f"   {'Seen':>4} {'Port':>4} {'P(mal.)':>8}   " + "   ".join(f"{name + ' ' + '/'.join(CLASSES):>32}" for name in engines))
    for i, (seen, port) in enumerate(contexts):
        cells = "   ".join(f"{'  '.join(f'{v:.4f}' for v in p[i].tolist()):>32}" for p in answers.values())
        print(f"   {seen:>4} {port:>4} {p_malicious[i]:>8.4f}   {cells}")
    gap_p = gap(*[[p] for p in answers.values()])

    print("2. Loss and gradients of one batch")
    data = make_flows(batch)
    losses = {name: engine.loss_backward(*data) for name, engine in engines.items()}
    gap_g = gap([p.grad for p in old_net.parameters()], [p.grad for p in new_net.parameters()])
    print("   " + "   ".join(f"{name} loss {loss:.12f}" for name, loss in losses.items()))

    print(f"3. Training: {steps} steps from the same weights on the same batches")
    for step in range(steps):
        data = make_flows(batch)
        losses = [engine.loss_backward(*data) for engine in engines.values()]
        for engine in engines.values():
            engine.step()
        if step % 50 == 0 or step == steps - 1:
            print(f"   step {step:3d}   DeepProbLog loss {losses[0]:.6f}   DeepLog loss {losses[1]:.6f}")
    x, contexts, labels = make_flows(300)
    predicted = {name: engine.probabilities(x, contexts).argmax(1) for name, engine in engines.items()}
    for name, p in predicted.items():
        print(f"   {name:12s} test accuracy {(p == torch.tensor(labels)).double().mean():.3f}")
    gap_w = gap(old_net.parameters(), new_net.parameters())

    print(f"\nLargest difference: probabilities {gap_p:.1e}, gradients {gap_g:.1e}, trained weights {gap_w:.1e}")
    assert max(gap_p, gap_g) < 1e-12 and gap_w < 1e-8 and torch.equal(*predicted.values())
    print("DeepLog and DeepProbLog agree.")


if __name__ == "__main__":
    main()
