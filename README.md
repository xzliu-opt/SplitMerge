# Split-Merge Algorithm

Official MATLAB implementation of the **Split-Merge** algorithm for accelerated dominant eigenvector computation.

## Overview

Computing the dominant eigenvector of symmetric positive semidefinite (PSD) matrices is a cornerstone operation in numerous optimization-driven applications such as PCA, spectral clustering, and PageRank. Traditional methods based on the *Quotient* formulation often suffer from slow convergence and reliance on prior spectral knowledge.

**Split-Merge** takes a fundamentally different approach by leveraging the *Difference* formulation, which reinterprets the classical power method as a first-order optimization algorithm. This perspective enables the development of accelerated variants that achieve faster convergence without additional computational cost.

### Key Features

- 🚀 **>10× Speedup**: Consistently outperforms the classical power method and state-of-the-art methods on both synthetic and real-world datasets
- 🔧 **Decomposition-Free**: Operates solely via matrix-vector products—no matrix decomposition or inversion required
- 📊 **No Spectral Knowledge Required**: Achieves accelerated convergence without prior knowledge of eigenvalues
- 🎯 **Theoretically Grounded**: The power method emerges as a special case within our generalized family of Difference-based methods
- 📈 **Scalable**: Demonstrates strong efficiency and scalability for large-scale problems

## Repository Structure

```
SplitMerge/
├── EP/                          # Standard Eigenvalue Problem
│   ├── split_merge.m            # Core algorithm
│   ├── generate_psd_matrix.m    # Test matrix generation
│   └── demo.m                   # Demo script
├── GEP/                         # Generalized Eigenvalue Problem
│   ├── split_merge_gep.m        # Core algorithm for GEP
│   ├── generate_gep_matrices.m  # Test matrix pair generation
│   └── demo.m                   # Demo script
└── README.md                    # This file
```

## Quick Start

### Standard Eigenvalue Problem (EP)

```matlab
% Navigate to EP folder
cd EP

% Run the demo
demo
```

Or use the algorithm directly:

```matlab
% Generate a test PSD matrix
n = 1024;
spectrum = [1, 0.99, sort(rand(1, n-2) * 0.99, 'descend')];
[A, u1_true, ~] = generate_psd_matrix(n, spectrum);

% Initialize and run Split-Merge
x0 = randn(n, 1); x0 = x0 / norm(x0);
result = split_merge(A, x0, 500, 1e-6, u1_true);

% Display results
fprintf('Iterations: %d\n', result.iter);
fprintf('Eigenvalue estimate: %.8f\n', result.mu);
```

### Generalized Eigenvalue Problem (GEP)

```matlab
% Navigate to GEP folder
cd GEP

% Run the demo
demo
```

Or use the algorithm directly:

```matlab
% Generate test matrix pair (A, B)
n = 1024;
[A, B, u1_true, lambda1_true, ~] = generate_gep_matrices(n, 100, 80);

% Initialize and run Split-Merge for GEP
x0 = randn(n, 1);
result = split_merge_gep(A, B, x0, 500, 1e-6, u1_true);

% Display results
fprintf('Iterations: %d\n', result.iter);
fprintf('Eigenvalue estimate: %.8f (true: %.8f)\n', result.mu, lambda1_true);
```

## Requirements

- MATLAB R2021a or later
- No additional toolboxes required

## Citation

If you find this code useful for your research, please cite our papers:

```bibtex
@article{liu2025splitmerge,
  title={Split-Merge: A Difference-based Approach for Dominant Eigenvalue Problem},
  author={Liu, Xiaozhi and Xia, Yong},
  journal={arXiv preprint arXiv:2501.15131},
  year={2025}
}

@article{liu2025splitmerge_gep,
  title={Split-Merge Revisited: A Scalable Approach to Generalized Eigenvalue Problems},
  author={Liu, Xiaozhi and Xia, Yong},
  journal={arXiv preprint arXiv:2507.02389},
  year={2025}
}
```

## Contact

- **Xiaozhi Liu** - [xzliu@buaa.edu.cn](mailto:xzliu@buaa.edu.cn)
