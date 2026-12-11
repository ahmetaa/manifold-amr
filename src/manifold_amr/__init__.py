from manifold_amr.active import compute_mis_weights
from manifold_amr.amr import (
    AMRStats,
    CoarseTrunk,
    NeuralAMRHead,
    NeuralAMRNet,
    RefinementCore,
    RefinementLevel,
    extend_lr_scheduler,
    update_amr_cosine_lr,
)
from manifold_amr.baselines import (
    DeepEnsembleResNet,
    FlatMoE,
    MCDropoutResNetMLP,
    MultiScaleFourierMLP,
    ResNetMLP,
    count_parameters,
    count_total_parameters,
)
from manifold_amr.conflict import (
    ConflictMonitor,
    ConflictStats,
    calibrated_tau_eff,
    compute_error_kurtosis,
    effective_output_dim,
)
from manifold_amr.gates import LocalizedZoomGate
from manifold_amr.kernels import TRITON_AVAILABLE
from manifold_amr.router import C2PrototypePatchRouter

__version__ = "0.6.0"

__all__ = [
    "__version__",
    "AMRStats",
    "C2PrototypePatchRouter",
    "CoarseTrunk",
    "ConflictMonitor",
    "ConflictStats",
    "DeepEnsembleResNet",
    "FlatMoE",
    "LocalizedZoomGate",
    "MCDropoutResNetMLP",
    "MultiScaleFourierMLP",
    "NeuralAMRHead",
    "NeuralAMRNet",
    "RefinementCore",
    "RefinementLevel",
    "ResNetMLP",
    "TRITON_AVAILABLE",
    "calibrated_tau_eff",
    "compute_error_kurtosis",
    "compute_mis_weights",
    "count_parameters",
    "count_total_parameters",
    "effective_output_dim",
    "extend_lr_scheduler",
    "update_amr_cosine_lr",
]
