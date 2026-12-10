from manifold_amr.amr import (
    AMRStats,
    C2PrototypePatchRouter,
    CoarseTrunk,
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

__version__ = "0.4.0"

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
    "NeuralAMRNet",
    "RefinementCore",
    "RefinementLevel",
    "ResNetMLP",
    "calibrated_tau_eff",
    "compute_error_kurtosis",
    "count_parameters",
    "count_total_parameters",
    "effective_output_dim",
    "extend_lr_scheduler",
    "update_amr_cosine_lr",
]
