function [A, B, u1, lambda1, info] = generate_gep_matrices(n, cond_A, cond_B)
%GENERATE_GEP_MATRICES Generate matrix pair (A, B) for Generalized Eigenvalue Problem.
%
%   Constructs a symmetric PSD matrix A and symmetric PD matrix B with
%   prescribed condition numbers for testing GEP algorithms. The dominant
%   generalized eigenvector and eigenvalue are also returned.
%
%   The GEP is defined as: A * u = lambda * B * u
%
%   Syntax:
%       [A, B, u1, lambda1, info] = generate_gep_matrices(n, cond_A, cond_B, spectrum_type)
%
%   Input:
%       n             - (scalar) Dimension of the matrices.
%       cond_A        - (scalar) Condition number of matrix A (default: 100).
%       cond_B        - (scalar) Condition number of matrix B (default: 10).
%
%   Output:
%       A       - (n x n) Symmetric PSD matrix.
%       B       - (n x n) Symmetric PD matrix.
%       u1      - (n x 1) Dominant generalized eigenvector of (A, B).
%       lambda1 - (scalar) Dominant generalized eigenvalue.
%       info    - (struct) Additional information:
%                 .spectrum_A    - Eigenvalues of A
%                 .spectrum_B    - Eigenvalues of B

    %% Input validation and default values
    if nargin < 2 || isempty(cond_A)
        cond_A = 100;
    end
    if nargin < 3 || isempty(cond_B)
        cond_B = 10;
    end
    
    %% Generate shared orthogonal basis
    [U, ~] = qr(randn(n, n));
    [V, ~] = qr(randn(n, n));
    
    %% Generate spectrum for A
    lambda_A_max = 1;
    lambda_A_min = 1 / cond_A;
    
    spectrum_A = linspace(lambda_A_max, lambda_A_min, n)';
    
    %% Generate spectrum for B
    lambda_B_max = 1;
    lambda_B_min = 1 / cond_B;
    
    spectrum_B = linspace(lambda_B_max, lambda_B_min, n)';
    
    %% Construct matrices
    A = U * diag(spectrum_A) * U';
    B = V * diag(spectrum_B) * V';
    
    % Ensure exact symmetry
    A = (A + A') / 2;
    B = (B + B') / 2;
    
    [u1,lambda1] = eigs(A, B, 1, 'la');
    
    %% Prepare info struct
    info.spectrum_A = spectrum_A;
    info.spectrum_B = spectrum_B;
end
