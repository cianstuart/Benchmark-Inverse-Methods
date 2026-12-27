"""
TuRBO-1 Bayesian Optimization, with two surrogates

surrogate="scalar" : One GP on y = -log(-loglik) 
surrogate="pca": PCA of the fields, one GP per component score

Both variants share the same trust region and acquisition function. 
Number of PCA components is chosen to explain "var_explained" of the variance in the fields.
"""
import math
import random
import time
from dataclasses import dataclass

import numpy as np
import torch    # BoTorch is built on top of PyTorch

from botorch.acquisition.logei import qLogExpectedImprovement               # acquisition function for BO
from botorch.acquisition.objective import GenericMCObjective                # used for the PCA surrogate to define the acquisition function 
from botorch.fit import fit_gpytorch_mll                                    # fits the GP model to the data
from botorch.models import SingleTaskGP                                     # surrogate GP 
from botorch.models.transforms import Standardize                           # used to standardize the training data before fitting the GP
from botorch.optim import optimize_acqf                                     # optimizes the acquisition function to find the next point to evaluate
from botorch.sampling import SobolQMCNormalSampler                 
from gpytorch.mlls import ExactMarginalLogLikelihood
from torch.quasirandom import SobolEngine

torch.set_default_dtype(torch.double) # Recommended for BoTorch due to inverting when fitting GPs

# Trust region state dataclass
@dataclass
class TrustRegion:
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
        if new_value > self.best_value + 1e-3*abs(self.best_value):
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

        self.best_value = max(self.best_value, float(new_value))
        self.restart = self.length <= self.length_min

# PCA of the fields
class PCA:
    # Keep the smalllest k components that explain var_explained of the variance in the fields 
    # Each field gets flattened to a vector of length P, and the fields are stacked into a tensor of shape (n,P)
    # F - F_avg = U S V^T, but we dont store U
    def __init__(self, fields, var_explained=0.999, max_components=20):
        self.mean = fields.mean(0)  # average field
        centered_fields = fields - self.mean
        _, S, Vt = torch.linalg.svd(centered_fields, full_matrices=False)

        # Determine the number of components to keep based on the explained variance
        frac_var_explained = torch.cumsum(S**2, 0) / (S**2).sum()
        k = min(int(torch.searchsorted(frac_var_explained, var_explained)) + 1, max_components)

        # Discard empty components
        rank = int((S > 1e-10*S[0]).sum())
        k = max(1, min(k, rank))

        self.k = k
        self.var_explained = float(frac_var_explained[k - 1])
        self.V = Vt[:k].T  # shape (P, k)

    def score(self, fields):
        # Project the centered fields onto the PCA components to get the scores
        centered_fields = fields - self.mean
        return centered_fields @ self.V  # shape (n, k)

# BO solver class
class BO_solver:
    """
    __init__ arguments:

    lower: lower bounds of the search space 
    upper: upper bounds of the search space 
    n_iter: number of BO iterations
    n_init: number of initial random points to evaluate before starting BO (sobol)
    batch_size: number of proposed points per iteration (q)

    var_explained: fraction of variance to explain with PCA 
    max_components: maximum number of PCA components to keep 

    max_train: number of training points to use for the GP 
    n_mc: number of Monte Carlo samples to use for the acquisition function 
    n_restart: number of restarts to use for the optimization 
    raw_samples: number of raw samples to use for the optimization 
    verbose: whether to print progress information
    """
    def __init__(self, lower, upper, surrogate="pca", n_iter=200, n_init=None, batch_size=1, var_explained=0.999, 
                 max_components=20, max_train=300, n_mc = 64, n_restart=3, raw_samples=128, seed = 42, verbose=False):
        if surrogate not in ("scalar", "pca"):
            raise ValueError("Surrogate must be either 'scalar' or 'pca'")
        
        self.lower = torch.as_tensor(lower, dtype=torch.double)
        self.upper = torch.as_tensor(upper, dtype=torch.double)
        self.surrogate = surrogate

        self.n_iter, self.n_init, self.batch_size, self.max_train = n_iter, n_init, batch_size, max_train
        self.var_explained, self.max_components, self.n_mc = var_explained, max_components, n_mc
        self.n_restart, self.raw_samples, self.seed, self.verbose = n_restart, raw_samples, seed, verbose

    def to_params(self, u):
        # Convert from unit hypercube to parameter space
        return self.lower + (self.upper - self.lower) * u

    def evaluate(self, points):
        # Run the forward model and return the loglikelihoods for the given points
        fields = []
        for u in points:
            theta = self.to_params(u).numpy()
            field = self.model.forward(theta)

            fields.append(torch.as_tensor(np.asarray(field), dtype=torch.double).reshape(-1))

        fields = torch.stack(fields)  # shape (n, P)
        loglik= -0.5 * ((self.obs - fields)**2).sum(dim=1) / self.sigma**2
        self.n_calls += len(points)
        return fields, loglik

    def random_start(self, n_params, n_points):
        # Generate random points in the unit hypercube using Sobol
        sobol_seed = int(torch.randint(0, 10**6, (1,)))
        return SobolEngine(dimension=n_params, scramble=True, seed=sobol_seed).draw(n_points).double()

    # Surrogate modelling
    def fit_scalar_gp(self, points, loglik):
        # One GP on y = -log(-loglik)
        y = -torch.log(-loglik + 1e-12)  # Avoid log(0)
        gp = SingleTaskGP(points, y.unsqueeze(-1), outcome_transform=Standardize(m=1))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))

        # Expected Improvement acquisition function
        acq = qLogExpectedImprovement(gp, best_f = y.max())
        return gp, acq

    def fit_pca_gp(self, points, fields):
        # PCA of the fields
        pca = PCA(fields, var_explained=self.var_explained, max_components=self.max_components)
        self.pca_log.append((pca.k, pca.var_explained))

        # Scores
        train_scores = pca.score(fields)  # shape (n, k) 
        obs_scores = pca.score(self.obs) # shape (k,)

        # Fit one GP per PCA component
        gp = SingleTaskGP(points, train_scores, outcome_transform=Standardize(m=train_scores.shape[-1]))
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))

        # Calculate approximate loglik from the PCA scores
        sigma = self.sigma

        def loglik_from_scores(scores, X=None):
            return -0.5 * ((scores - obs_scores)**2).sum(dim=-1) / sigma**2

        # Expected improvement, estimated via Monte Carlo sampling
        sampler = SobolQMCNormalSampler(sample_shape=torch.Size([self.n_mc]), seed=int(torch.randint(0, 10**6, (1,))))
        acq = qLogExpectedImprovement(gp, best_f=loglik_from_scores(train_scores).max(), objective=GenericMCObjective(loglik_from_scores), sampler=sampler)
        return gp, acq

    # Add the trust region box
    @staticmethod
    def box_around(center, gp, length):
        # Box around center point, stretched per parameter according to the GP lengthscale (long lengthscales = less sensitive = larger box)
        kernel = gp.covar_module
        kernel = getattr(kernel, "base_kernel", kernel)  # Get the kernel
        lengthscales = kernel.lengthscale.detach() 

        n_params = center.numel()
        weights = lengthscales.reshape(-1,n_params).mean(dim=0)  # average over GP
        weights = weights / weights.prod()**(1/n_params)  # keeps the volume of the box constant, but stretches it along the long lengthscales

        low = (center - weights*length/2).clamp(0, 1)
        high = (center + weights*length/2).clamp(0, 1)
        return torch.stack([low, high])

    # Main solver loop
    def solve(self, obs, model, seed=None, sigma=0.01):
        # Set the random seed 
        if seed is None:
            seed = self.seed
        torch.manual_seed(seed)
        np.random.seed(seed%2**32)
        random.seed(seed)

        self.model = model
        self.obs = torch.as_tensor(np.asarray(obs), dtype=torch.double).reshape(-1)
        self.sigma = sigma
        n_params = self.lower.numel()
        n_init = self.n_init or 2*n_params  # default to 2*d initial points

        self.n_calls = 0
        self.n_restarts = -1 # -1 because we increment at the start of the loop
        self.history = []
        self.pca_log = []
        t_start = time.perf_counter()

        best_point, best_loglik = None, -math.inf
        step = 0

        while step < self.n_iter:
            # (Re)start the trust region run
            self.n_restarts += 1
            points = self.random_start(n_params, n_init)
            fields, loglik = self.evaluate(points)
            if float(loglik.max()) > best_loglik:
                best_loglik = float(loglik.max())
                best_point = points[loglik.argmax()].clone()
            
            region = TrustRegion(dim=n_params, batch_size=self.batch_size, best_value=float(loglik.max())) # The best loglik within the current trust region run

            while step < self.n_iter and not region.restart:
                # Centre the trust region around the best point so far
                center = points[loglik.argmax()]

                # Train the surrogate with at most max_train points nearest the center
                if len(points) > self.max_train:
                    dists = torch.cdist(points, center.unsqueeze(0)).squeeze(-1)
                    nearest = dists.argsort()[:self.max_train]
                else:
                    nearest = torch.arange(len(points))

                # Fit the surrogate model and build the acquisition function
                if self.surrogate == "scalar":
                    gp, acq = self.fit_scalar_gp(points[nearest], loglik[nearest])
                else:
                    gp, acq = self.fit_pca_gp(points[nearest], fields[nearest])

                # Choose the next point by optimizing the acquisition function within the trust region
                box = self.box_around(center, gp, region.length)
                next_point, _ = optimize_acqf(acq, bounds=box, q=self.batch_size, sequential=True,  # pick sequentially (helps with large batches)
                              num_restarts=self.n_restart, raw_samples=self.raw_samples)

                # Evaluate the next point
                next_field, next_loglik = self.evaluate(next_point)
                region.update(float(next_loglik.max()))
                step += 1

                # Add the new point to the history and update the best point
                points = torch.cat([points, next_point])
                fields = torch.cat([fields, next_field])
                loglik = torch.cat([loglik, next_loglik])

                if float(next_loglik.max()) > best_loglik:
                    best_loglik = float(next_loglik.max())
                    best_point = next_point[next_loglik.argmax()].clone()

                # Store the number of calls, best loglik, best point, and elapsed time in the history
                self.history.append((self.n_calls, best_loglik, self.to_params(best_point).numpy(), time.perf_counter() - t_start, self.n_restarts))
                if self.verbose:
                    print(f"[{self.surrogate}] step {step:4d}  calls {self.n_calls:5d} "
                          f"best loglik {best_loglik:12.2f}  box size {region.length:.3f}")      


        return self.to_params(best_point).numpy()
    


            
