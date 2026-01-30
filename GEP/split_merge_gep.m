function result = split_merge_gep(A, B, x0, max_iter, tol, x_true)
%SPLIT_MERGE_GEP for dominant generalized eigenvector computation.
%
%   This function computes the dominant generalized eigenvector of the matrix
%   pair (A, B) using the Split-Merge algorithm extended to the Generalized
%   Eigenvalue Problem (GEP). The algorithm achieves accelerated convergence
%   by exploiting the splitting structure within a majorization-minimization
%   framework in a transformed domain.
%
%   The algorithm solves the GEP difference formulation:
%       min_{x} x' * B * x - (x' * A * x)^{1/2}
%
%   where A is symmetric positive semidefinite and B is symmetric positive definite.
%
%   Reference:
%       Liu, X. and Xia, Y. "Split-Merge Revisited: A Scalable Approach to
%       Generalized Eigenvalue Problems." arXiv preprint arXiv:2507.02389 (2025).
%
%   Syntax:
%       result = split_merge_gep(A, B, x0, max_iter, tol, x_true)
%
%   Input:
%       A        - (n x n) Symmetric positive semidefinite matrix.
%       B        - (n x n) Symmetric positive definite matrix.
%       x0       - (n x 1) Initial vector, not B-orthogonal to the dominant
%                  generalized eigenvector.
%       max_iter - (scalar) Maximum number of iterations (default: 1000).
%       tol      - (scalar) Convergence tolerance
%       x_true   - (n x 1) Ground truth dominant generalized eigenvector
%                  (for evaluation only).
%
%   Output:
%       result   - Struct containing:
%                  .x        - (n x 1) Approximate dominant generalized eigenvector.
%                  .mu       - (scalar) Generalized eigenvalue estimate: (x'Ax) / (x'Bx).
%                  .corr     - (k x 1) Correlation history with ground truth.
%                  .iter     - (scalar) Number of iterations performed.
%                  .time     - (scalar) CPU time in seconds.

    %% Input validation and initialization
    x = x0(:);  % Ensure column vector
    
    % Preallocate correlation history
    corr_history = zeros(max_iter + 1, 1);
    corr_history(1) = abs(x' * x_true) / (norm(x) * norm(x_true));
    
    %% Precompute Cholesky decomposition of B (done once)
    % B = L * L', used for efficient linear system solves: B^{-1} * v = L' \ (L \ v)
    tic;
    L = chol(B, 'lower');
    
    %% Main iteration loop
    for k = 1:max_iter
        % ------------------------------------------------------------------
        % Step 1: Compute matrix-vector products
        % ------------------------------------------------------------------
        Ax = A * x;                        % A * x
        xTAx = x' * Ax;                    % x' * A * x
        
        % ------------------------------------------------------------------
        % Step 2: Solve linear system for B^{-1} * A * x
        % ------------------------------------------------------------------
        % y = B^{-1} * Ax via Cholesky: solve L * L' * y = Ax
        y_temp = L \ Ax;
        y = L' \ y_temp;                   % y = B^{-1} * A * x
        
        % ------------------------------------------------------------------
        % Step 3: Compute higher-order products
        % ------------------------------------------------------------------
        Ay = A * y;                        % A * B^{-1} * A * x
        xTAy = x' * Ay;                    % x' * A * B^{-1} * A * x
        
        % Compute residual vector: A*B^{-1}*A*x - (x'*A*B^{-1}*A*x)/(x'*A*x) * A*x
        z_residual = Ay - (xTAy / xTAx) * Ax;
        
        % Solve linear system for B^{-1} * z_residual
        z_temp = L \ z_residual;
        z = L' \ z_temp;                   % z = B^{-1} * z_residual
        
        % ------------------------------------------------------------------
        % Step 4: Compute scalar quantities
        % ------------------------------------------------------------------
        zTz_residual = z' * z_residual;    % z_k' * B^{-1} * z_k
        mu = 2 * sqrt(xTAx);               % Eigenvalue estimate: 2 * (x'Ax)^{1/2}
        
        % delta_k = x'*A*B^{-1}*A*B^{-1}*A*x - (x'*A*B^{-1}*A*x)^2 / (x'*A*x)
        delta = y' * Ay - xTAy^2 / xTAx;
        
        % ------------------------------------------------------------------
        % Step 5: Compute adaptive regularization parameter rho
        % ------------------------------------------------------------------
        rho = 1;
        
        % eta = (z_k' * B^{-1} * z_k) / (mu * delta_k)
        eta = zTz_residual / (mu * delta);
        
        % Adjust rho to ensure positive definiteness of surrogate Hessian H
        if eta >= 1
            rho = 1.2 * eta;               % Guarantee H > 0 (positive definite)
        end
        
        % ------------------------------------------------------------------
        % Step 6: Compute update coefficients and perform Split-Merge update
        % ------------------------------------------------------------------
        sigma = rho - eta;                 % sigma_k = rho - eta (equivalent form)
        
        % Coefficients: zeta = 1/mu, omega = 1/(mu^2 * sigma)
        % Update: x_{k+1} = zeta * B^{-1}*A*x + omega * B^{-1}*A*B^{-1}*A*x
        %                 = y / mu + z / (mu^2 * sigma)
        x = y / mu + z / (mu^2 * sigma);
        
        % ------------------------------------------------------------------
        % Step 7: Evaluate convergence criterion
        % ------------------------------------------------------------------
        corr = abs(x' * x_true) / (norm(x) * norm(x_true));
        corr_history(k + 1) = corr;
        
        % Check termination condition
        if corr > 1 - tol
            break
        end
    end
    
    cpu_time = toc;
    
    %% Prepare output
    result.x = x / norm(x);                        % Normalized eigenvector estimate
    result.mu = (x' * A * x) / (x' * B * x);       % Generalized eigenvalue: (x'Ax)/(x'Bx)
    result.corr = corr_history(1:k+1);             % Trim correlation history
    result.iter = k;                               % Number of iterations performed
    result.time = cpu_time;                        % Total CPU time
    
end
