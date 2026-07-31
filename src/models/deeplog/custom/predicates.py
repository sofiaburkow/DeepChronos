import torch
from deeplog.formula.predicates import Predicate
from deeplog import Symbol


# ============================================================
# DeepLog Predicate-based context classifier
# ============================================================
class ContextIdPredicate(Predicate[torch.Tensor, torch.Tensor]):
    """
    Deterministic DeepLog predicate that encodes the current attack context.

    Logical usage:

        context_classifier(Context, K) :: context_id(Context, K).

    Meaning:

        P(context_id(Context, K)) = 1.0 if Context == K
                                   = 0.0 otherwise

    The first argument ``Context`` is a runtime input (the scalar context id).
    The second argument ``K`` is bound by ``between(0,3,K)`` in the logic
    program, so it is resolved as a constant by :meth:`_resolve_argument`.
    """

    functor = "context_classifier"
    arity = 2
    structure = "probability"

    def _resolve_argument(
        self,
        symbol: Symbol,
        index: int,
        /,
    ) -> float | Symbol:
        """
        Resolve the second argument (K) to a numeric constant when possible.
        The first argument (Context) stays a runtime symbol.
        """
        if index == 1:
            try:
                return float(symbol[0])
            except (ValueError, TypeError, IndexError):
                return symbol
        return symbol

    def forward_predicate(
        self,
        context: torch.Tensor,
        k: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return a one-hot-style probability for each grounding of K.

        Args:
            context: Runtime context vectors, shape [batch * n_evaluations, D].
                The scalar context id is stored in the first column.
            k: Ground values of K from ``between(0,3,K)``,
                shape [batch * n_evaluations] or [batch * n_evaluations, 1].

        Returns:
            Tensor of shape [batch * n_evaluations] with values in {0.0, 1.0}.
        """
        context_id = context[:, 0].squeeze(-1).float()
        # Move K to the same device as the runtime context. This is needed
        # because DeepLog's ModuleCircuit creates the empty-symbol tensor on
        # CPU, which can pull the constant buffer back to CPU during
        # materialisation on non-CPU backends.
        k = k.squeeze(-1).float().to(context_id.device)
        return (context_id == k).float()



def test_context_id_predicate() -> None:
    """
    Unit-style test for ContextIdPredicate without compiling a full logic program.
    """
    print()
    print("=" * 80)
    print("Testing ContextIdPredicate directly")
    print("=" * 80)

    predicate = ContextIdPredicate([])

    # Simulate the materialized inputs DeepLog would provide.
    # context: [batch * n_evaluations, D]  (scalar id in first column)
    # k:       [batch * n_evaluations]
    context = torch.tensor(
        [[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [0.0, 0.0], [1.0, 0.0]],
        dtype=torch.float32,
    )
    k = torch.tensor([0.0, 1.0, 2.0, 3.0, 3.0, 2.0], dtype=torch.float32)

    outputs = predicate.forward_predicate(context, k)

    print("context ids:", context[:, 0])
    print("k:          ", k)
    print("outputs:    ", outputs)

    expected = torch.tensor([1.0, 1.0, 1.0, 1.0, 0.0, 0.0], dtype=torch.float32)

    assert torch.allclose(outputs, expected), (
        f"Unexpected outputs. Got {outputs}, expected {expected}"
    )

    print("ContextIdPredicate direct test passed.")



if __name__ == "__main__":
    test_context_id_predicate()