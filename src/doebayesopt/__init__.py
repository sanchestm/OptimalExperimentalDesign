"""doebayesopt: cost-aware constrained DOE and BO for DIY SPRI protocol optimization."""

from .config import ProtocolBounds, ProtocolConstants
from .candidates import ProtocolSpace
from .doe import CostAwareDOptimalDesign
from .utility import UtilityScorer, pareto_mask, summarize_pareto
from .bo import BotorchGPSurrogate, CostAwareGPSampler, expected_improvement
from .staged_model import StagedLatentLinearModel
from .validation import make_validation_plan

__all__ = [
    "ProtocolBounds",
    "ProtocolConstants",
    "ProtocolSpace",
    "CostAwareDOptimalDesign",
    "UtilityScorer",
    "pareto_mask",
    "summarize_pareto",
    "BotorchGPSurrogate",
    "CostAwareGPSampler",
    "expected_improvement",
    "StagedLatentLinearModel",
    "make_validation_plan",
    "DOEProject",
    "ParameterSpec",
    "OutcomeSpec",
    "UtilityTerm",
    "default_spri_project",
    "GenericCandidateGenerator",
    "project_to_dataset",
    "save_project_dataset",
    "load_project_dataset",
    "GenericCostAwareDOptimalDesign",
    "GenericBotorchGPSurrogate",
    "GenericCostAwareGPSampler",
    "ProjectUtilityScorer",
    "ModelDiagnostics",
    "make_model_zoo",
    "SparseSymbolicRegressor",
]

from .project import (
    DOEProject,
    ParameterSpec,
    OutcomeSpec,
    UtilityTerm,
    default_spri_project,
    GenericCandidateGenerator,
    project_to_dataset,
    save_project_dataset,
    load_project_dataset,
)
from .generic import (
    GenericCostAwareDOptimalDesign,
    GenericBotorchGPSurrogate,
    GenericCostAwareGPSampler,
)
from .utility import ProjectUtilityScorer

from .ml_models import ModelDiagnostics, make_model_zoo, SparseSymbolicRegressor

from .validation_benchmarks import validate_initial_96, run_optimization_benchmark

from .validation_misspecification import run_misspecification_benchmark, summarize_misspecification
