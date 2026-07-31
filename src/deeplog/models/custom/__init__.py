from .modules import *
from .predicates import *


modules = {
    "lstm_classifier": LSTMClassifier,
    "context_classifier": ContextNet,
    "seen_classifier": SeenFlagsNet,
    "port_classifier": PortNet,
}