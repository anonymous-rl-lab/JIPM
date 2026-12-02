"""Published genetic-interaction matrix-completion baselines.

No real-data fitting occurs at import. See README.md for upstream provenance,
objective mappings, and the limits of the endpoint/residual adaptation.
"""

from .emf_numpy import fit_emf, emf_objective_and_gradient
from .ngmc_adapter import fit_ngmc
from .result import FrozenMatrixCompletion

__all__ = ["fit_emf", "fit_ngmc", "FrozenMatrixCompletion", "emf_objective_and_gradient"]
