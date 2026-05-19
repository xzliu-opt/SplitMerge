function result = split_merge(A, x0, max_iter, tol, x_true)
%SPLIT_MERGE Dominant eigenvector computation via Split-Merge.
%
%   This function computes the dominant eigenvector of a symmetric positive
%   semidefinite (PSD) matrix using the Split-Merge algorithm, which achieves
%   accelerated convergence by exploiting the splitting structure of PSD matrices
%   within a majorization-minimization framework.
%
%   Reference:
%       Liu, X. and Xia, Y. "Split-Merge: A Difference-based Approach for 
%       Dominant Eigenvalue Problem." arXiv preprint arXiv:2501.15131 (2025).
%
%   Syntax:
%       result = split_merge(A, x0, max_iter, tol, x_true)
%
%   Input:
%       A        - (n x n) Symmetric positive semidefinite matrix.
%       x0       - (n x 1) Initial vector, not orthogonal to
%                  the dominant eigenvector.
%       max_iter - (scalar) Maximum number of iterations.
%       tol      - (scalar) Convergence tolerance for correlation with ground
%                  truth, i.e., stops when |<x, x_true>| / ||x|| > 1 - tol.
%       x_true   - (n x 1) Ground truth dominant eigenvector (for evaluation).
%
%   Output:
%       result   - Struct containing:
%                  .x       - (n x 1) Approximate dominant eigenvector.
%                  .mu      - (scalar) Eigenvalue estimate: 2 * sqrt(x' * A * x).
%                  .corr    - ((k+1) x 1) Correlation history with ground truth.
%                  .iter    - (scalar) Number of iterations performed.

    %% Input validation and initialization
    x = x0(:);  % Ensure column vector
    
    epsilon_res = 1e-10;  % Tolerance for the residual vector r_k
    epsilon_sigma = 1e-10; % Safeguard parameter for rho_k
    
    % Preallocate correlation history
    corr_history = zeros(max_iter + 1, 1);
    corr_history(1) = abs(x' * x_true) / norm(x);
    
    %% Main iteration loop
    for k = 1:max_iter
        % ------------------------------------------------------------------
        % Step 1: Compute matrix-vector products
        % ------------------------------------------------------------------
        Ax = A * x;                    
        A2x = A * Ax;                  
        
        % ------------------------------------------------------------------
        % Step 2: Compute scalars mu_k and alpha_k
        % ------------------------------------------------------------------
        xTAx = x' * Ax;                
        xTA2x = x' * A2x;              
        
        mu = 2 * sqrt(xTAx);           % Principal magnitude estimator
        alpha = xTA2x / xTAx;          % Rayleigh quotient
        
        % ------------------------------------------------------------------
        % Step 3: Compute residual vector r_k and check early stopping
        % ------------------------------------------------------------------
        rk = A2x - alpha * Ax;         
        norm_rk_sq = rk' * rk;
        norm_rk = sqrt(norm_rk_sq);
        
        if norm_rk <= epsilon_res
            break;
        end
        
        % ------------------------------------------------------------------
        % Step 4: Compute adaptive parameters gamma_k, rho_k, sigma_k
        % ------------------------------------------------------------------
        AxTrk = Ax' * rk;
        gamma = norm_rk_sq / AxTrk;    % Asymptotic tracker of sub-dominant spectrum
        
        % Asymptotic scaling factor with safeguard
        rho = max([1, alpha / mu, gamma / (mu * (1 - epsilon_sigma))]);
        
        sigma = 1 - gamma / (rho * mu);
        
        % ------------------------------------------------------------------
        % Step 5: Split-Merge update
        % ------------------------------------------------------------------
        omega = 1 / (mu^2 * sigma * rho);
        zeta = 1 / mu - alpha * omega; 
        
        x = zeta * Ax + omega * A2x;   
        
        % ------------------------------------------------------------------
        % Step 6: Evaluate correlation convergence criterion
        % ------------------------------------------------------------------
        corr = abs(x' * x_true) / norm(x);
        corr_history(k + 1) = corr;
        
        % Check termination condition based on ground truth correlation
        if corr > 1 - tol
            break;
        end
    end
    
    %% Prepare output
    result.x = x;                      % Unnormalized eigenvector estimate
    result.mu = mu;                    % Eigenvalue estimate
    result.corr = corr_history(1:k+1); % Trim correlation history
    result.iter = k;                   % Number of iterations performed
    
end
