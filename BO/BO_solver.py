"""
TuRBO-1 Bayesian Optimization, with two surrogates

surrogate="scalar" : One GP on y = -log(-loglik) 
surrogate="pca"': PCA of the fields, one GP per component score

Both variants share the same trust region and acquisition function. 
Number of PCA components is chosen to explain "var_explained" of the variance in the fields.
"""
import math
from dataclasses import dataclass

import numpy as np
import torch    # BoTorch is built on top of PyTorch

from botorch.acquisition.logei import qLogExpectedImprovement               # acquisition function for BO
from botorch.acquisition.objective import GenericMCObjective                # used for the PCA surrogate to define the acquisition function 
from botorch.fit import fit_gpytorch_mll                                    # fits the GP model to the data
from botorch.models import SingleTaskGP                                     # surrogate GP 
from botorch.models.transforms import Standardize                           # used to standardize the training data before fitting the GP
from botorch.optim import optimize_acqf                                     # optimizes the acquisition function to find the next point to evaluate
from botorch.sampling.samplers import SobolQMCNormalSampler                 
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

torch.set_default_dtype(torch.double) # Recommended for BoTorch due to inverting when fitting GPs

# Trust region state dataclass
@dataclass
class TuRBOState:
    dim: int
    batch_size: int = 1
    length: float = 0.8  # Initial trust region length
    length_min: float = 0.5 ** 7  # Minimum trust region length (when to restart)
    length_max: float = 1.6  # Maximum trust region length
    success_threshold: int = 3  # Number of successes before expanding the trust region
    failure_threshold: int = None  # Number of failures before shrinking the trust region
    success_count: int = 0  # Current number of successes
    failure_count: int = 0  # Current number of failures
    best_value: float = -math.inf  # Best loglik in the trust region run
    restart: bool = False  # Whether to restart the trust region run

    def __post_init__(self):
        # Set the failure threshold based on the batch size and dimensionality 
        if self.failure_threshold is None:
            self.failure_threshold = math.ceil(max(4.0 / self.batch_size, self.dim / self.batch_size))

    def update(self, new_value):
        # Count succes/failure, then grow/shrink or restart the trust region (only meaningful improvements)
        if new_value.max() > self.best_value + 1e-3*abs(self.best_value):
            self.success_count += 1
            self.failure_count = 0
        else:
            self.success_count = 0
            self.failure_count += 1

        if self.success_count == self.success_threshold:
            self.length = min(2.0 * self.length, self.length_max) # double the trust region length
            self.success_count = 0
        elif self.failure_count == self.failure_threshold:
            self.length /= 2.0 # halve the trust region length
            self.failure_count = 0

        self.best_value = max(self.best_value, float(new_value.max()))
        self.restart = self.length <= self.length_min