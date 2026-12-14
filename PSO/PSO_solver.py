import numpy as np
import pyswarms as ps
from dataclasses import dataclass
from forward_model.forward_solver import ForwardSolver
"Run test with pytest -s PSO/test_PSO_solver.py to see the output of the print statements"

@dataclass
class PSO_Results:
    best_position: np.ndarray
    best_log_likelihood: float
    history: list
    n_calls: int

class PSO_Solver:
    '''
    PSO (Particle Swarm Optimization) solver for the inverse problem: 
    given an observed field T_obs, find the best source parameters that minimize the cost function.
    The cost function is defined as the negative log-likelihood of the observed field given the predicted field.
    '''
    def __init__(self, params, n_particles=50, n_iterations=400, noise_std=0.01, seed=42, options = None):
        self.model = ForwardSolver(params)
        self.options = options if options is not None else {'c1': 1.4962, 'c2': 1.4962, 'w': 0.7298}
        self.N_SOURCE = params.N_SOURCE
        self.SOURCE_DIM = params.SOURCE_DIM
        self.N_PARTICLES = n_particles  # Number of particles in the swarm
        self.N_ITERATIONS = n_iterations  # Number of iterations for PSO
        self.NOISE_STD = noise_std
        self.seed = seed  # Reproducibility seed for random number generation

        self.N_CALLS = 0  # Counter for the number of calls to the forward solver

        assert self.SOURCE_DIM == 4, "Bounds are defined for 4 params per source."
        self.lower = np.array([0, 0, 0.05, 0] * self.N_SOURCE)  # Lower bounds 
        self.upper = np.array([1, 1, 1, 1] * self.N_SOURCE)  # Upper bounds 

    def cost_function(self, theta, T_obs):
        self.N_CALLS += 1  
        # Compute the cost function (negative log-likelihood) for a given set of source parameters theta and observed field T_obs.
        error = T_obs - self.model.forward(theta)
        return 0.5 * np.sum((error / self.NOISE_STD) ** 2)

    def optimize(self, T_obs):
        self.N_CALLS = 0  
        '''
        Run the PSO optimizer to find the best source parameters that minimize the cost function given the observed field T_obs.
        '''
        # Define the objective function for PSO
        def objective_function(x):
            return np.array([self.cost_function(x[i], T_obs) for i in range(x.shape[0])])

        # Random number generator for reproducibility, pyswarms uses np.random internally so we can't use np.random.default_rng.
        np.random.seed(self.seed)

        # Set up the PSO optimizer
        #c1: cognitive parameter (personal best), c2: social parameter (global best), w: inertia weight (velocity update)

        optimizer = ps.single.GlobalBestPSO(n_particles=self.N_PARTICLES, dimensions=self.N_SOURCE * self.SOURCE_DIM,
                                            options=self.options, bounds=(self.lower, self.upper), bh_strategy='reflective')

        # Perform optimization, cost results times -1 to convert to log-likelihood
        best_cost, best_position = optimizer.optimize(objective_function, iters=self.N_ITERATIONS, verbose=False)
        return PSO_Results(best_position=best_position, best_log_likelihood=-1*best_cost, history=[-c for c in optimizer.cost_history], n_calls=self.N_CALLS)  
