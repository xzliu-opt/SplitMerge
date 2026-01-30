function result = split_merge(A, x0, max_iter, tol, x_true)
%SPLIT_MERGE Dominant eigenvector computation via Split-Merge.
%
%   This function computes the dominant eigenvector of a symmetric positive
%   semidefinite (PSD) matrix using the Split-Merge algorithm, which achieves
%   accelerated convergence by exploiting the splitting structure of PSD matrices
%   within a majorization-minimization framework.
%
%   The algorithm solves the Auchmuty difference formulation:
%       min_{x} ||x||^2 - (x' * A * x)^{1/2}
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
%       x0       - (n x 1) Initial vector with unit norm, not orthogonal to
%                  the dominant eigenvector.
%       max_iter - (scalar) Maximum number of iterations (default: 1000).
%       tol      - (scalar) Convergence tolerance for correlation with ground
%                  truth, i.e., stops when |<x, x_true>| / ||x|| > 1 - tol.
%       x_true   - (n x 1) Ground truth dominant eigenvector (for evaluation).
%
%   Output:
%       result   - Struct containing:
%                  .x       - (n x 1) Approximate dominant eigenvector.
%                  .mu      - (scalar) Eigenvalue estimate: 2 * sqrt(x' * A * x).
%                  .corr    - (k x 1) Correlation history with ground truth.
%                  .iter    - (scalar) Number of iterations performed.

    %% Input validation and initialization
    x = x0(:);  % Ensure column vector
    
    % Preallocate correlation history
    corr_history = zeros(max_iter + 1, 1);
    corr_history(1) = abs(x' * x_true) / norm(x);
    
    %% Main iteration loop
    for k = 1:max_iter
        % ------------------------------------------------------------------
        % Step 1: Compute matrix-vector products (reuse for efficiency)
        % ------------------------------------------------------------------
        Ax = A * x;                    % First-order term: A * x
        A2x = A * Ax;                  % Second-order term: A^2 * x
        
        % ------------------------------------------------------------------
        % Step 2: Compute inner products
        % ------------------------------------------------------------------
        xTAx = x' * Ax;                % x' * A * x
        xTA2x = x' * A2x;              % x' * A^2 * x
        xTA3x = Ax' * A2x;             % x' * A^3 * x = (Ax)' * (A^2 x)
        
        % ------------------------------------------------------------------
        % Step 3: Compute eigenvalue estimate and residual variance
        % ------------------------------------------------------------------
        mu = 2 * sqrt(xTAx);             % Eigenvalue estimate: mu_k = 2 * (x'Ax)^{1/2}
        nu = xTA3x - xTA2x^2 / xTAx;     % Residual: x'A^3x - (x'A^2x)^2 / (x'Ax)
        
        % ------------------------------------------------------------------
        % Step 4: Split-Merge update
        % ------------------------------------------------------------------
        if nu == 0
            % Degenerate case: reduce to normalized power iteration
            x = Ax / mu;
        else
            % Compute adaptive regularization parameter rho
            rho = 1;
            
            % Compute eta = (1/mu) * ||F'v||^2 / nu^2
            % where ||F'v||^2 = ||A^2x||^2 - 2*(x'A^2x)*(x'A^3x)/(x'Ax) + (x'A^2x)^3/(x'Ax)^2
            norm_FTv_sq = A2x' * A2x - 2 * xTA2x * xTA3x / xTAx + xTA2x^3 / xTAx^2;
            eta = (1 / mu) * (norm_FTv_sq / nu);
            
            % Adjust rho to ensure positive definiteness of surrogate Hessian H
            if rho <= eta
                rho = 1.2 * eta;       % Guarantee H > 0 (positive definite)
            end
            
            % Compute update coefficients
            sigma = 1 - eta / rho;
            omega = 1 / (mu^2 * rho * sigma);      % Coefficient for A^2 * x term
            zeta = 1 / mu - omega * xTA2x / xTAx;  % Coefficient for A * x term
            
            % Split-Merge update: x_{k+1} = zeta * Ax + omega * A^2x
            x = zeta * Ax + omega * A2x;
        end
        
        % ------------------------------------------------------------------
        % Step 5: Evaluate convergence criterion
        % ------------------------------------------------------------------
        corr = abs(x' * x_true) / norm(x);
        corr_history(k + 1) = corr;
        
        % Check termination condition
        if corr > 1 - tol
            break
        end
    end
    
    %% Prepare output
    result.x = x;            % Normalized eigenvector estimate
    result.mu = mu;                    % Eigenvalue estimate
    result.corr = corr_history(1:k+1); % Trim correlation history
    result.iter = k;                   % Number of iterations performed
    
end
