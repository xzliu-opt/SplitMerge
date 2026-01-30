%% DEMO_SPLIT_MERGE_GEP Demonstration of Split-Merge for Generalized Eigenvalue Problem
%
%   This script demonstrates the Split-Merge algorithm for computing the
%   dominant generalized eigenvector of a matrix pair (A, B), where A is
%   symmetric PSD and B is symmetric PD.
%
%   Reference:
%       Liu, X. and Xia, Y. "Split-Merge Revisited: A Scalable Approach to
%       Generalized Eigenvalue Problems." arXiv preprint arXiv:2507.02389 (2025).

clear; clc; close all;

%% ========================================================================
%  Experiment Settings
%  ========================================================================
fprintf('=============================================================\n');
fprintf('  Split-Merge Algorithm Demo for GEP\n');
fprintf('=============================================================\n\n');

% Random seed for reproducibility
rng(42);

% Problem parameters
n = 1024;                      % Matrix dimension
cond_A = 100;                  % Condition number of A
cond_B = 80;                   % Condition number of B

% Algorithm parameters
max_iter = 500;                % Maximum iterations
tol = 1e-6;                   % Convergence tolerance

%% ========================================================================
%  Generate Test Matrices
%  ========================================================================
fprintf('>> Generating GEP matrix pair (A, B)...\n');
fprintf('   Dimension:     n = %d\n', n);
fprintf('   cond(A):       %.2e\n', cond_A);
fprintf('   cond(B):       %.2e\n', cond_B);

[A, B, u1_true, lambda1_true, ~] = generate_gep_matrices(n, cond_A, cond_B);

%% ========================================================================
%  Initialize Starting Vector
%  ========================================================================
x0 = randn(n, 1);

% Ensure x0 is not B-orthogonal to dominant eigenvector
init_corr = abs(x0' * u1_true) / (norm(x0) * norm(u1_true));
fprintf('>> Initial correlation with u1: %.6f\n\n', init_corr);

%% ========================================================================
%  Run Split-Merge Algorithm for GEP
%  ========================================================================
fprintf('>> Running Split-Merge algorithm for GEP...\n');
result_sm = split_merge_gep(A, B, x0, max_iter, tol, u1_true);

fprintf('   Iterations:         %d\n', result_sm.iter);
fprintf('   Runtime:            %.4f seconds\n', result_sm.time);
fprintf('   Final correlation:  %.12f\n', result_sm.corr(end));
fprintf('   Eigenvalue estimate: %.8f (true: %.8f)\n', result_sm.mu, lambda1_true);