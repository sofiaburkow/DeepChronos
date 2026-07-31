import torch
import torch.nn as nn
import torch.nn.functional as F

from src.networks.lstm import LSTMClassifier as LSTMClassifier


# ============================================================
# Scalar-based context predicate
# ============================================================
class ContextNet(nn.Module):
    """
    Deterministic network predicate used by:

        context_classifier(Context,K) :: context_id(Context,K).

    Input Context has shape [batch, FEATURE_DIM].
    The first column stores the actual scalar context id.

    Output:
      one-hot distribution over K in {0,1,2,3}
    """
    def __init__(self, num_steps: int = 4):
        super().__init__()
        self.num_steps = num_steps

    def forward(self, context: torch.Tensor) -> torch.Tensor:
        if context.dim() == 1:
            context = context.unsqueeze(0)

        context_id = context[:, 0].long()
        context_id = torch.clamp(context_id, min=0, max=self.num_steps)

        return F.one_hot(context_id, num_classes=self.num_steps + 1).float()
    

class OneHotToDigitNet(nn.Module):
    """
    Deterministic network predicate used by:

        onehot_to_step(OneHot,Step) :: step_id(OneHot,Step).

    Input OneHot has shape [batch, FEATURE_DIM].
    The first `num_steps` entries are interpreted as step flags.

    Example for num_steps = 3:
        [0,0,0] -> Step = 0
        [1,0,0] -> Step = 1
        [1,1,0] -> Step = 2
        [1,1,1] -> Step = 3
    """
    def __init__(self):
        super().__init__()

    def forward(self, flags: torch.Tensor) -> torch.Tensor:
        if flags.dim() == 1:
            flags = flags.unsqueeze(0)
        # cumulative product gives the valid prefix mask.
        #
        # Example:
        #   flags      = [1, 1, 0, 1]
        #   cumprod    = [1, 1, 0, 0]
        #   sum        = 2
        #
        # So the context ID is 2.
        step_id = torch.sum(flags, dim=1, keepdim=True)

        print(f"onehot flags: {flags} -> last seen step: {step_id}")

        return step_id


# ============================================================
# New seen-step flags predicate
# ============================================================
class SeenFlagsNet(nn.Module):
    """
    Deterministic network predicate used by:

        seen_classifier(Seen,K) :: seen_context(Seen,K).

    Input Seen has shape [batch, FEATURE_DIM].

    The first `num_steps` entries are interpreted as step flags:

        Seen[:, 0] = has seen step1
        Seen[:, 1] = has seen step2
        ...
        Seen[:, num_steps - 1] = has seen stepN

    Output has shape [batch, num_steps + 1].

    Class semantics:

        K = 0 -> []
        K = 1 -> [step1]
        K = 2 -> [step1, step2]
        ...
        K = N -> [step1, step2, ..., stepN]

    Example for num_steps = 3:

        [0, 0, 0] -> K = 0
        [1, 0, 0] -> K = 1
        [1, 1, 0] -> K = 2
        [1, 1, 1] -> K = 3

    Non-prefix flags are handled conservatively:

        [1, 0, 1] -> K = 1
        [0, 1, 1] -> K = 0

    because the context is the longest valid prefix of seen steps.
    """

    def __init__(
        self,
        num_steps: int,
        threshold: float = 0.5,
        strict_feature_dim: bool = True,
    ):
        super().__init__()

        if num_steps < 1:
            raise ValueError(f"`num_steps` must be >= 1, got {num_steps}.")

        self.num_steps = num_steps
        self.num_classes = num_steps + 1
        self.threshold = threshold
        self.strict_feature_dim = strict_feature_dim

    def forward(self, seen: torch.Tensor) -> torch.Tensor:
        if seen.dim() == 1:
            seen = seen.unsqueeze(0)

        if seen.dim() != 2:
            raise ValueError(
                f"`seen` must have shape [batch, feature_dim] or [feature_dim], "
                f"got shape {tuple(seen.shape)}."
            )

        if self.strict_feature_dim and seen.shape[1] < self.num_steps:
            raise ValueError(
                f"`seen` has feature dimension {seen.shape[1]}, but "
                f"`num_steps={self.num_steps}` requires at least {self.num_steps} features."
            )

        # Shape: [batch, num_steps]
        flags = seen[:, : self.num_steps] > self.threshold

        # Convert boolean flags to integers:
        # True  -> 1
        # False -> 0
        flags_int = flags.long()

        # cumulative product gives the valid prefix mask.
        #
        # Example:
        #   flags      = [1, 1, 0, 1]
        #   cumprod    = [1, 1, 0, 0]
        #   sum        = 2
        #
        # So the context ID is 2.
        valid_prefix = torch.cumprod(flags_int, dim=1)

        # Shape: [batch]
        context_id = valid_prefix.sum(dim=1)

        # Shape: [batch, num_steps + 1]
        return F.one_hot(context_id, num_classes=self.num_classes).float()


# ============================================================
# Destination-port/internal predicate
# ============================================================
class PortNet(nn.Module):
    """
    Deterministic network predicate used by:

        port_classifier(Port,P) :: port_kind(Port,P).

    Input Port has shape [batch, FEATURE_DIM].

    Port[:, 0] is an internal-destination flag:
      0 -> external/non-internal destination
      1 -> internal/sensitive destination

    Output:
      P = 0 -> external/non-internal
      P = 1 -> internal/sensitive
    """

    def __init__(self, num_ports: int = 2):
        super().__init__()
        self.num_ports = num_ports

    def forward(self, port: torch.Tensor) -> torch.Tensor:
        if port.dim() == 1:
            port = port.unsqueeze(0)

        is_internal = port[:, 0] > 0.5
        label = is_internal.long()

        return F.one_hot(label, num_classes=self.num_ports).float()