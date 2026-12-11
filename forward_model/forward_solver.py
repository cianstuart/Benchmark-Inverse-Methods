import numpy as np
import parameters as params

class ForwardSolver:
    '''
    Solver for the forward model: spatial grid with N_SOURCE sources and nonlinearity factor ALPHA.
    Sources are parametrized as a  Gaussian distribution G_i(x,y) with 
    1. Mean at the source location (x,y).
    2. Standard deviation sigma.
    3. Amplitude A.

    The observed field is T(x,y) = tanh(S(x,y)) 
    where S(x,y) is the sum of all sources at (x,y) after diffusion iterations.

    A speedup is implemented by precomputing the Laplacian operator and using it in the diffusion iterations.
    '''
    def __init__(self, params):
        self.N = params.N
        self.DIF_COEF = params.DIF_COEF
        self.DIF_TIME = params.DIF_TIME
        self.N_SOURCE = params.N_SOURCE
        self.SOURCE_DIM = params.SOURCE_DIM

        # Intitialize grid
        x = np.linspace(0, 1, self.N)
        y = np.linspace(0, 1, self.N)
        self.h = x[1] - x[0]                      # pixel size
        self.X, self.Y = np.meshgrid(x, y)      

        # Time stepping
        dt = 0.2 * self.h**2 / self.DIF_COEF  # stable dt uses 0.25, 0.2 for safety
        self.n_iter = int(np.ceil(self.DIF_TIME / dt))
        dt = self.DIF_TIME / self.n_iter  # adjust dt to match total diffusion time
        a = dt*self.DIF_COEF

        # 1D Laplacian, it either looks at bottom and top neighbors or left and right neighbors, then we can combine them to get the 2D Laplacian.
        L1 = (np.diag(np.full(self.N, -2.0))
              + np.diag(np.ones(self.N - 1), 1)
              + np.diag(np.ones(self.N - 1), -1))
        L1[0, 0] = L1[-1, -1] = -1.0
        L1 /= self.h**2

        # Diaganaloze L1
        lam, self.V = np.linalg.eigh(L1)

        # Combine effects
        self.decay = (1.0 + a*(lam[:, None] + lam[None, :]))**self.n_iter

    def reshape_sources(self, sources):
        '''
        Sources are provided as a flat array of shape (N_SOURCE * SOURCE_DIM,).
        where sources = [x1, y1, sigma1, A1, x2, y2, sigma2, A2, ..., xN_SOURCE, yN_SOURCE, sigmaN_SOURCE, AN_SOURCE]
        Reshape them into a 2D array of shape (N_SOURCE, SOURCE_DIM).
        '''
        assert sources.size == self.N_SOURCE * self.SOURCE_DIM, f"Sources should have size {self.N_SOURCE * self.SOURCE_DIM}"
        return sources.reshape((self.N_SOURCE, self.SOURCE_DIM))

    def calculate_laplacian(self, field):
        '''
        Estimate the Laplacian of the field using finite differences. Grid has equal spacings of self.h in both x and y directions. 
        Thus Laplacian(i,j) = (field(i+1,j) + field(i-1,j) + field(i,j+1) + field(i,j-1) - 4*field(i,j)) / self.h**2.
        Edge points are handled by assuming gradient is zero outside the grid (Neumann boundary conditions) thus pad with edge values.

        Kept for reference, but not used in the final implementation since we use a more efficient method using eigen decomposition of the Laplacian operator.s
        '''
        padded_field = np.pad(field, pad_width=1, mode='edge')
        h = self.h

        laplacian = (
            padded_field[2:, 1:-1] +                # one row below
            padded_field[:-2, 1:-1] +               # one row above
            padded_field[1:-1, 2:] +                # one column to the right
            padded_field[1:-1, :-2] -               # one column to the left
            4 * padded_field[1:-1, 1:-1]            # center point
        ) / h**2   
        return laplacian

    def diffuse(self, S):
        '''
        Apply all diff steps at once
        '''
        # Decompose S into the eigenbasis of the Laplacian operator, apply the decay factor, and then reconstruct S.s
        S_hat = self.V.T @ S @ self.V
        S_hat *= self.decay
        S_diffused = self.V @ S_hat @ self.V.T
        return S_diffused
    
    def forward(self, sources):
        '''
        Compute the forward model given the sources.

        Args:
            sources: np array of shape (N_SOURCE, SOURCE_DIM) where each row is (x, y, sigma, A)

        x,y are continuous coordinates of the source in range [0, 1], unit grid has NxN pixels
        sigma is the normalized standard deviation of the Gaussian [0.05, 1], scaled to [0.01, 0.2] (cant have zero standard deviation)
        and A is the normalized amplitude [0,1], scaled to [0, 5] (allow zero amplitude sources to ).

        Forward model implements a diffusion-like process where each source gets spread out over the grid using the Laplacian.
        To make it nonlinear, we apply a tanh()-function after the diffusion step.
        Returns:
            T: A numpy array of shape (N, N) representing the observed field.
        '''

        # Check that sources have the correct shape
        sources_r = self.reshape_sources(sources)
        assert sources_r.shape == (self.N_SOURCE, self.SOURCE_DIM), f"Sources should have shape ({self.N_SOURCE}, {self.SOURCE_DIM})"


        '''
        OLD IMPLEMENTATION:
        
        # Create a grid of coordinates
        x = np.linspace(0, 1, self.N)
        y = np.linspace(0, 1, self.N)

        self.h = x[1] - x[0] # pixel size

        X, Y = np.meshgrid(x, y)

        # Initialize the source field S(x,y)
        S = np.zeros((self.N, self.N))

        # Sum contributions from each source
        for i in range(self.N_SOURCE):
            x_i, y_i, sigma_i, A_i = sources_r[i]
            # Scale the source parameters to the grid   
            sigma_i = sigma_i / 5  # Scale sigma to [0, 1/5]
            A_i = A_i * 5  # Scale A to [0, 5]
            G_i = A_i * np.exp(-((X - x_i)**2 + (Y - y_i)**2) / (2 * sigma_i**2))
            S += G_i

        # Diffusion iterations
        dt = 0.2 * self.h**2 / self.DIF_COEF  # stable dt uses 0.25, 0.2 for safety
        n_iter = int(np.ceil(self.DIF_TIME / dt))
        dt = self.DIF_TIME / n_iter  # adjust dt to match total diffusion time

        for _ in range(n_iter):  
            S += dt*self.DIF_COEF*self.calculate_laplacian(S)

        # Compute the observed field T(x,y)
        T = np.tanh(S)

        return T
        '''
        # Sum contributions from each source
        S = np.zeros((self.N, self.N))
        for i in range(self.N_SOURCE):
            x_i, y_i, sigma_i, A_i = sources_r[i]
            sigma_i = sigma_i / 5  # Scale sigma to [0, 1/5]
            A_i = A_i * 5          # Scale A to [0, 5]
            S += A_i * np.exp(-((self.X - x_i)**2 + (self.Y - y_i)**2) / (2 * sigma_i**2))

        # Diffuse the source field
        S_diffused = self.diffuse(S)
        return np.tanh(S_diffused)