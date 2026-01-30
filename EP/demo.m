%% DEMO_SPLIT_MERGE Demonstration of the Split-Merge Algorithm
%
%   This script demonstrates the Split-Merge algorithm for computing the
%   dominant eigenvector of symmetric positive semidefinite (PSD) matrices.
%
%   Reference:
%       Liu, X. and Xia, Y. "Split-Merge: A Difference-based Approach for 
%       Dominant Eigenvalue Problem." arXiv preprint arXiv:2501.15131 (2025).

clear; clc; close all;

%% ========================================================================
%  Experiment Settings
%  ========================================================================
fprintf('=============================================================\n');
fprintf('  Split-Merge Algorithm Demo\n');
fprintf('  Dominant Eigenvector Computation for PSD Matrices\n');
fprintf('=============================================================\n\n');

% Random seed for reproducibility
rng(42);

% Problem parameters
n = 1024;                      % Matrix dimension
lambda1 = 1.0;                 % Dominant eigenvalue
Delta = 1e-2;                  % Eigengap: Delta = lambda1 - lambda2

% Algorithm parameters
max_iter = 1000;                % Maximum iterations
tol = 1e-6;                    % Convergence tolerance

%% ========================================================================
%  Generate Test Matrix
%  ========================================================================
fprintf('>> Generating PSD matrix...\n');
fprintf('   Dimension:    n = %d\n', n);
fprintf('   Eigengap:     Delta = %.2e\n', Delta);

% Construct spectrum: lambda1 > lambda2 >= ... >= lambda_n >= 0
lambda2 = lambda1 - Delta;
spectrum = [lambda1, lambda2, sort(rand(1, n-2) * lambda2, 'descend')];

% Generate PSD matrix with prescribed spectrum
[A, u1_true, ~] = generate_psd_matrix(n, spectrum);

fprintf('   Eigenvalues:  lambda1 = %.4f, lambda2 = %.4f\n', lambda1, lambda2);
fprintf('   Condition:    lambda2/lambda1 = %.4f\n\n', lambda2/lambda1);

%% ========================================================================
%  Initialize Starting Vector
%  ========================================================================
x0 = randn(n, 1);
x0 = x0 / norm(x0);            % Normalize to unit norm

% Ensure x0 is not orthogonal to dominant eigenvector
init_corr = abs(x0' * u1_true);
fprintf('>> Initial correlation with u1: %.6f\n\n', init_corr);

%% ========================================================================
%  Run Split-Merge Algorithm
%  ========================================================================
fprintf('>> Running Split-Merge algorithm...\n');
tic;
result_sm = split_merge(A, x0, max_iter, tol, u1_true);
time_sm = toc;

fprintf('   Iterations:   %d\n', result_sm.iter);
fprintf('   Runtime:      %.4f seconds\n', time_sm);
fprintf('   Final corr:   %.12f\n', result_sm.corr(end));
fprintf('   Eigenvalue:   %.8f (true: %.8f)\n\n', result_sm.mu, lambda1);