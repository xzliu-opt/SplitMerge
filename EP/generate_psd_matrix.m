function [A, u1, U] = generate_psd_matrix(n, spectrum)
%GENERATE_PSD_MATRIX Generate a symmetric PSD matrix with prescribed spectrum.
%
%   Constructs a symmetric positive semidefinite (PSD) matrix with specified
%   eigenvalues by generating a random orthogonal basis. This utility function
%   is designed for reproducible numerical experiments in eigenvalue algorithms.
%
%   Syntax:
%       [A, u1, U] = generate_psd_matrix(n, spectrum)
%
%   Input:
%       n        - (scalar) Dimension of the matrix.
%       spectrum - (n x 1) or (1 x n) Vector of eigenvalues in descending order,
%                  i.e., spectrum(1) >= spectrum(2) >= ... >= spectrum(n) >= 0.
%
%   Output:
%       A  - (n x n) Symmetric PSD matrix with A = U * diag(spectrum) * U'.
%       u1 - (n x 1) Dominant eigenvector corresponding to spectrum(1).
%       U  - (n x n) Orthogonal matrix of eigenvectors, where U(:,i) corresponds
%            to spectrum(i).
%
%   Reference:
%       Liu, X. and Xia, Y. "Split-Merge: A Difference-based Approach for 
%       Dominant Eigenvalue Problem." arXiv preprint arXiv:2501.15131 (2025).

    %% Input validation
    spectrum = spectrum(:);  % Ensure column vector
    assert(length(spectrum) == n, ...
        'GENERATE_PSD_MATRIX:DimensionMismatch', ...
        'Length of spectrum (%d) must equal n (%d).', length(spectrum), n);
    assert(all(spectrum >= 0), ...
        'GENERATE_PSD_MATRIX:InvalidSpectrum', ...
        'All eigenvalues must be non-negative for PSD matrix.');
    
    %% Generate random orthogonal matrix via QR decomposition
    % Drawing from standard Gaussian and applying QR yields a uniformly
    % distributed random orthogonal matrix (Haar measure on O(n)).
    [U, ~] = qr(randn(n, n));
    
    %% Construct PSD matrix via spectral decomposition
    % A = U * D * U' where D = diag(spectrum)
    A = U * diag(spectrum) * U';
    
    % Ensure exact symmetry (compensate for numerical errors)
    A = (A + A') / 2;
    
    %% Extract dominant eigenvector
    u1 = U(:, 1);
end