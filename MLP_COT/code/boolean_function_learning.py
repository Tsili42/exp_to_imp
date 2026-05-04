"""
Boolean Function Learning with Neural Networks
Experiments on learning functions f:{-1,1}^n -> {-1,1} or f:{0,1}^n -> {0,1}
using gradient descent on feedforward fully connected neural networks.
"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Optional, Tuple, List, Dict, Any, Union
from scipy.special import eval_legendre, eval_hermite
import sympy as sp
from sympy.parsing.sympy_parser import parse_expr
from tqdm import tqdm
import math
import itertools
import os
import json
import hashlib
from collections import Counter
import warnings
import signal
import time


def get_basis_function_info(n_vars: int, basis_functions_to_plot: List[str]) -> Tuple[List[str], List[int]]:
    """
    Get labels and indices for a specific list of basis functions.

    Args:
        n_vars: Number of variables.
        basis_functions_to_plot: List of strings like ["1", "x1", "x1*x2"].

    Returns:
        A tuple of (labels, indices).
    """
    labels = []
    indices = []

    for label in basis_functions_to_plot:
        labels.append(label)
        if label == "1":
            indices.append(0)
            continue

        # Convert "x1*x3" into var_indices [0, 2]
        var_indices = [int(var[1:]) - 1 for var in label.split('*')]
        
        index = 0
        for i in var_indices:
            if i >= n_vars:
                raise ValueError(f"Variable index {i+1} in '{label}' is out of range for n_vars={n_vars}")
            index |= (1 << i)
        indices.append(index)
            
    return labels, indices


def params_to_str(params: Dict[str, Any]) -> str:
    """Creates a concise, filesystem-safe string from a dictionary of parameters."""
    parts = []
    # Define a subset of key parameters to include in the folder name
    key_params = ['n_vars', 'f', 'depth', 'width', 'lr', 'bs', 'steps', 'epochs', 'd_prime']

    for key in key_params:
        if key in params:
            # Abbreviate and format
            val = params[key]
            if isinstance(val, float):
                val = f"{val:.0e}"
            val_str = str(val)
            # Truncate long values (e.g. function expressions) to keep
            # directory names short and readable.  The trailing hash
            # ensures uniqueness, so we only need enough text for humans.
            if len(val_str) > 60:
                val_hash = hashlib.md5(val_str.encode()).hexdigest()[:8]
                val_str = val_str[:50] + "_" + val_hash
            parts.append(f"{key}{val_str}")

    # Add a short hash of all params to ensure uniqueness
    all_params_str = json.dumps(params, sort_keys=True)
    h = hashlib.md5(all_params_str.encode()).hexdigest()[:6]
    parts.append(h)

    result = "_".join(parts)
    # Final safety: ensure the name fits in 255 bytes (ext4 limit)
    if len(result.encode('utf-8')) > 250:
        h_long = hashlib.md5(result.encode()).hexdigest()[:12]
        result = result[:237] + "_" + h_long
    return result

class BooleanFunction:
    """Represents a Boolean function that can be evaluated on inputs."""
    
    def __init__(self, expression: str, n_vars: int, domain: str = "bipolar"):
        """
        Initialize a Boolean function.
        
        Args:
            expression: String expression like "x1*x2*x3*x4" or "x1 + x2 - x1*x2"
            n_vars: Number of variables
            domain: Either "bipolar" for {-1,1}^n or "binary" for {0,1}^n
        """
        self.expression = expression
        self.n_vars = n_vars
        self.domain = domain
        
        # Create symbolic variables
        self.vars = [sp.Symbol(f'x{i+1}') for i in range(n_vars)]
        
        # Parse the expression
        self.sympy_expr = parse_expr(expression)
        
        # Create a lambdified function for efficient evaluation
        self.func = sp.lambdify(self.vars, self.sympy_expr, 'numpy')
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the function on input tensor x.
        
        Args:
            x: Input tensor of shape (..., n_vars)
            
        Returns:
            Output tensor of shape (...)
        """
        # Convert to numpy for sympy evaluation
        x_np = x.detach().cpu().numpy()
        
        # Handle single input vs batch
        if x_np.ndim == 1:
            result = self.func(*x_np)
        else:
            # For batch inputs, evaluate each sample
            results = []
            for sample in x_np:
                results.append(self.func(*sample))
            result = np.array(results)
        
        # Convert back to tensor
        result_tensor = torch.tensor(result, dtype=x.dtype, device=x.device)
        
        # Ensure output is in correct domain
        if self.domain == "bipolar":
            return torch.sign(result_tensor)  # Map to {-1, 1}
        else:
            return torch.round(torch.sigmoid(result_tensor))  # Map to {0, 1}
    
    def __repr__(self):
        """Return a readable string representation of the BooleanFunction."""
        return f"BooleanFunction(expression='{self.expression}', n_vars={self.n_vars}, domain='{self.domain}')"


class Mod2ParityFunction:
    """
    Parity function over {0,1}^n using XOR (mod-2 addition).
    f(x) = x_{i1} XOR x_{i2} XOR ... XOR x_{ik}
    """

    def __init__(self, n_vars: int, parity_indices: List[int]):
        """
        Args:
            n_vars: Total number of variables.
            parity_indices: Indices of variables to XOR together (0-based).
        """
        self.n_vars = n_vars
        self.domain = "binary"
        self.parity_indices = sorted(parity_indices)
        vars_str = "*".join([f"x{i+1}" for i in self.parity_indices])
        self.expression = f"XOR_d{len(self.parity_indices)}"
        self._expression_verbose = vars_str

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 1:
            x = x.unsqueeze(0)
        # XOR = sum mod 2
        result = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for idx in self.parity_indices:
            result = result + x[:, idx]
        result = result % 2
        return result.squeeze() if x.shape[0] == 1 else result

    def __repr__(self):
        return f"Mod2ParityFunction(n_vars={self.n_vars}, indices={self.parity_indices})"


class NormalizedSparseFunction:
    """
    Normalized r-sparse function on the hypercube:
    f(x) = (1/r) * sum_{j=1}^r chi_{S_j}(x)
    where chi_S(x) = prod_{i in S} x_i (parity character on bipolar domain).

    This is a real-valued function (not boolean) that is r-sparse in the
    Fourier basis with each nonzero coefficient equal to 1/r.
    """
    def __init__(self, n_vars, monomials, domain="bipolar"):
        """
        Args:
            n_vars: number of variables d
            monomials: list of r lists of 0-based variable indices,
                       e.g. [[0,1,2], [3,4,5]] for chi_{x1x2x3} + chi_{x4x5x6}
            domain: must be "bipolar"
        """
        assert domain == "bipolar", "NormalizedSparseFunction only supports bipolar domain"
        self.n_vars = n_vars
        self.domain = domain
        self.monomials = monomials
        self.r = len(monomials)
        mono_strs = []
        for S in monomials:
            mono_strs.append("*".join(f"x{i+1}" for i in sorted(S)))
        self.expression = " + ".join(mono_strs)
        if self.r > 1:
            self.expression = f"(1/{self.r})({self.expression})"
        self.monomial_expressions = mono_strs

    def __call__(self, x):
        """Evaluate (1/r) * sum chi_Sj(x). x: (batch, n_vars) or (n_vars,)."""
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        result = torch.zeros(x.shape[0], device=x.device, dtype=x.dtype)
        for S in self.monomials:
            parity = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
            for i in S:
                parity = parity * x[:, i]
            result = result + parity
        result = result / self.r
        return result.squeeze(0) if squeeze else result

    def __repr__(self):
        return (f"NormalizedSparseFunction(n_vars={self.n_vars}, r={self.r}, "
                f"expression='{self.expression}')")


class ParityDecisionTree:
    """
    Parity decision tree on bipolar {-1,+1}^d.

    Depth L with each internal node at layer n in {1,...,L} being a parity of
    size k on the inputs. On evaluation: at layer n use the parity at the
    current path node; go left if its value is +1, right if -1. After L
    branchings the sample reaches one of 2^L leaves at layer L+1. Each leaf
    holds another size-k parity; the function output is that parity's value.

    Storage: `branching_parities[n-1]` is the list of 2^{n-1} parity index
    tuples at layer n (n=1..L), left-to-right. `output_parities` is the list
    of 2^L parity index tuples at layer L+1, left-to-right.
    """

    def __init__(self, n_vars, branching_parities, output_parities, domain="bipolar"):
        assert domain == "bipolar", "ParityDecisionTree only supports bipolar domain"
        self.n_vars = n_vars
        self.domain = domain
        self.L = len(branching_parities)
        for n, layer in enumerate(branching_parities, start=1):
            assert len(layer) == 2 ** (n - 1), (
                f"Layer {n} must have 2^{n-1}={2**(n-1)} parities, got {len(layer)}"
            )
        assert len(output_parities) == 2 ** self.L, (
            f"Output layer must have 2^L={2**self.L} parities, got {len(output_parities)}"
        )
        self.branching_parities = [[list(sorted(t)) for t in layer]
                                   for layer in branching_parities]
        self.output_parities = [list(sorted(t)) for t in output_parities]
        self.k = len(self.output_parities[0]) if self.output_parities else 0
        self.expression = self._format_expression()

    def to_dict(self):
        """Lossless structural serialization. Pair with `from_dict`."""
        return {
            "__type__": "ParityDecisionTree",
            "n_vars": self.n_vars,
            "domain": self.domain,
            "branching_parities": [[list(p) for p in layer]
                                   for layer in self.branching_parities],
            "output_parities": [list(p) for p in self.output_parities],
            "expression": self.expression,
        }

    @classmethod
    def from_dict(cls, d):
        return cls(
            n_vars=d["n_vars"],
            branching_parities=d["branching_parities"],
            output_parities=d["output_parities"],
            domain=d.get("domain", "bipolar"),
        )

    @classmethod
    def random(cls, n_vars, L, k, seed=0):
        """Sample a random depth-L, k-parity decision tree.

        Each parity (branching + output) is a uniform random size-k subset of
        {0,...,n_vars-1}. Parities are sampled independently; duplicates are
        allowed across layers (they're unlikely unless k is very small).
        """
        rng = np.random.RandomState(seed)
        assert k <= n_vars, f"k={k} > n_vars={n_vars}"
        branching = []
        for n in range(1, L + 1):
            layer = [sorted(rng.choice(n_vars, size=k, replace=False).tolist())
                     for _ in range(2 ** (n - 1))]
            branching.append(layer)
        output = [sorted(rng.choice(n_vars, size=k, replace=False).tolist())
                  for _ in range(2 ** L)]
        return cls(n_vars, branching, output)

    @staticmethod
    def _fmt_parity(indices):
        return "*".join(f"x{i+1}" for i in indices)

    def _format_expression(self):
        layers_str = []
        for layer in self.branching_parities:
            layers_str.append("[" + ",".join(self._fmt_parity(p) for p in layer) + "]")
        layers_str.append("[" + ",".join(self._fmt_parity(p) for p in self.output_parities) + "]")
        return "DT([" + ", ".join(layers_str) + "])"

    def all_parities(self):
        """All parity index tuples appearing in the tree (branching + output)."""
        flat = []
        for layer in self.branching_parities:
            flat.extend(layer)
        flat.extend(self.output_parities)
        return flat

    def _parity_values(self, x, parities):
        """Compute parity values for a list of index tuples.

        Returns tensor of shape (len(parities), batch).
        """
        out = []
        for idxs in parities:
            p = torch.ones(x.shape[0], device=x.device, dtype=x.dtype)
            for i in idxs:
                p = p * x[:, i]
            out.append(p)
        return torch.stack(out, dim=0)

    def __call__(self, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze = True
        else:
            squeeze = False
        B = x.shape[0]
        path_idx = torch.zeros(B, dtype=torch.long, device=x.device)
        for n in range(self.L):
            per = self._parity_values(x, self.branching_parities[n])  # (2^n, B)
            selected = per.gather(0, path_idx.unsqueeze(0)).squeeze(0)
            # bipolar parity values in {-1,+1}; go right (1) if -1, else left (0)
            branch = (selected < 0).long()
            path_idx = 2 * path_idx + branch
        per = self._parity_values(x, self.output_parities)  # (2^L, B)
        result = per.gather(0, path_idx.unsqueeze(0)).squeeze(0)
        return result.squeeze(0) if squeeze else result

    def __repr__(self):
        return (f"ParityDecisionTree(n_vars={self.n_vars}, L={self.L}, k={self.k}, "
                f"expression='{self.expression}')")


class DecisionTreeFunction(BooleanFunction):
    """Represents a fixed decision tree Boolean function."""
    
    def __init__(self, n_vars: int, depth: int, domain: str = "binary", 
                 tree_spec: dict = None, seed: int = None):
        """
        Initialize a decision tree function.
        
        Args:
            n_vars: Number of variables
            depth: Maximum depth of the decision tree
            domain: Either "bipolar" for {-1,1}^n or "binary" for {0,1}^n
            tree_spec: Specific tree structure (if None, creates a random one)
            seed: Random seed for reproducible trees (only used if tree_spec is None)
        """
        self.n_vars = n_vars
        self.depth = depth
        self.domain = domain
        self.seed = seed
        
        if tree_spec is not None:
            self.tree = tree_spec
            self.expression = "DecisionTree_custom"
        else:
            if seed is not None:
                np.random.seed(seed)
            self.tree = self._build_random_tree(depth)
            self.expression = f"DecisionTree_depth{depth}_seed{seed}"
        
        # Convert tree to efficient array representation for fast evaluation
        self._setup_efficient_representation()
        
    def _build_random_tree(self, depth):
        """Build a random decision tree."""
        if depth == 0:
            # Leaf node: return a random output
            return np.random.choice([0, 1] if self.domain == "binary" else [-1, 1])
        
        # Internal node: choose a random variable to split on
        split_var = np.random.randint(0, self.n_vars)
        left_tree = self._build_random_tree(depth - 1)
        right_tree = self._build_random_tree(depth - 1)
        
        return {
            'split_var': split_var,
            'left': left_tree,  # when variable is 0 (or -1)
            'right': right_tree  # when variable is 1
        }
    
    def _setup_efficient_representation(self):
        """Convert tree to arrays for efficient batch evaluation."""
        # Calculate number of nodes
        max_nodes = 2**(self.depth + 1) - 1
        
        # Arrays for efficient tree traversal
        self.split_vars = np.full(max_nodes, -1, dtype=np.int32)  # -1 means leaf
        self.leaf_values = np.zeros(max_nodes, dtype=np.float32)
        self.left_children = np.full(max_nodes, -1, dtype=np.int32)
        self.right_children = np.full(max_nodes, -1, dtype=np.int32)
        
        # Fill arrays using BFS
        self._fill_arrays(self.tree, 0)
    
    def _fill_arrays(self, tree, node_idx):
        """Fill the efficient representation arrays."""
        if isinstance(tree, (int, float, np.int64, np.float64)):
            # Leaf node
            self.leaf_values[node_idx] = float(tree)
            return
        
        # Internal node
        self.split_vars[node_idx] = tree['split_var']
        left_idx = 2 * node_idx + 1
        right_idx = 2 * node_idx + 2
        
        self.left_children[node_idx] = left_idx
        self.right_children[node_idx] = right_idx
        
        # Recursively fill children
        self._fill_arrays(tree['left'], left_idx)
        self._fill_arrays(tree['right'], right_idx)
    
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """
        Evaluate the decision tree on input tensor x using efficient tree traversal.
        GPU-optimized version that avoids unnecessary device transfers.
        
        Args:
            x: Input tensor of shape (batch_size, n_vars)
            
        Returns:
            Output tensor of shape (batch_size,)
        """
        original_device = x.device
        
        if x.ndim == 1:
            x = x.unsqueeze(0)
            squeeze_output = True
        else:
            squeeze_output = False
            
        batch_size = x.shape[0]
        
        # Convert tree arrays to tensors on the same device as input
        split_vars_tensor = torch.tensor(self.split_vars, dtype=torch.long, device=original_device)
        left_children_tensor = torch.tensor(self.left_children, dtype=torch.long, device=original_device)
        right_children_tensor = torch.tensor(self.right_children, dtype=torch.long, device=original_device)
        leaf_values_tensor = torch.tensor(self.leaf_values, dtype=x.dtype, device=original_device)
        
        # Start all samples at the root node
        node_indices = torch.zeros(batch_size, dtype=torch.long, device=original_device)

        # Traverse the tree for self.depth levels
        # After self.depth iterations, all paths must end in a leaf.
        for _ in range(self.depth):
            # Get split variables for current nodes
            current_split_vars = split_vars_tensor[node_indices]
            
            # Identify samples that are at leaf nodes (-1)
            is_leaf = (current_split_vars == -1)
            
            # If all samples have reached a leaf, we can stop.
            if torch.all(is_leaf):
                break
                
            # For non-leaf nodes, get the value of the variable to split on
            # x is (batch_size, n_vars), current_split_vars is (batch_size,).
            # We clamp to 0 for leaves to avoid index out of bounds; the result is masked out anyway.
            split_vars_for_gather = torch.clamp(current_split_vars, min=0)
            var_values = x.gather(1, split_vars_for_gather.unsqueeze(1)).squeeze(1)
            
            # Decide to go left or right based on variable value
            if self.domain == "binary":
                # 0 -> left, 1 -> right
                go_right = (var_values == 1)
            else:  # bipolar
                # -1 -> left, 1 -> right
                go_right = (var_values == 1)
            
            # Get children indices
            left_children = left_children_tensor[node_indices]
            right_children = right_children_tensor[node_indices]
            
            # Choose next node based on go_right
            next_node_indices = torch.where(go_right, right_children, left_children)
            
            # Update node_indices only for non-leaf nodes
            node_indices = torch.where(is_leaf, node_indices, next_node_indices)

        # Get the final leaf values
        results = leaf_values_tensor[node_indices]
        
        if squeeze_output:
            results = results.squeeze(0)
            
        return results
    
    @classmethod
    def create_specific_tree(cls, n_vars: int, domain: str = "binary", tree_type: str = "and4"):
        """Create a specific decision tree."""
        if tree_type == "and4":
            # Tree that outputs 1 only when x1=x2=x3=x4=1 (AND of first 4 variables)
            tree = {
                'split_var': 0,  # Split on x1
                'left': {  # x1 = 0
                    'split_var': 1,  # Split on x2
                    'left': 0,  # x1=0, x2=0 -> 0
                    'right': 0  # x1=0, x2=1 -> 0
                },
                'right': {  # x1 = 1
                    'split_var': 1,  # Split on x2
                    'left': 0,  # x1=1, x2=0 -> 0
                    'right': {  # x1=1, x2=1
                        'split_var': 2,  # Split on x3
                        'left': 0,  # x1=1, x2=1, x3=0 -> 0
                        'right': {  # x1=1, x2=1, x3=1
                            'split_var': 3,  # Split on x4
                            'left': 0,  # x1=1, x2=1, x3=1, x4=0 -> 0
                            'right': 1  # x1=1, x2=1, x3=1, x4=1 -> 1
                        }
                    }
                }
            }
            return cls(n_vars, depth=4, domain=domain, tree_spec=tree)
            
        elif tree_type == "parity4":
            # Tree that implements parity of first 4 variables: x1 XOR x2 XOR x3 XOR x4
            tree = {
                'split_var': 0,  # Split on x1
                'left': {  # x1 = 0, need odd parity of x2,x3,x4
                    'split_var': 1,  # Split on x2
                    'left': {  # x1=0, x2=0, need odd parity of x3,x4
                        'split_var': 2,  # Split on x3
                        'left': {  # x1=0, x2=0, x3=0, need x4=1
                            'split_var': 3,
                            'left': 0,  # x4=0 -> even parity -> 0
                            'right': 1  # x4=1 -> odd parity -> 1
                        },
                        'right': {  # x1=0, x2=0, x3=1, need x4=0
                            'split_var': 3,
                            'left': 1,  # x4=0 -> odd parity -> 1
                            'right': 0  # x4=1 -> even parity -> 0
                        }
                    },
                    'right': {  # x1=0, x2=1, need even parity of x3,x4
                        'split_var': 2,  # Split on x3
                        'left': {  # x1=0, x2=1, x3=0, need x4=0
                            'split_var': 3,
                            'left': 1,  # x4=0 -> odd parity -> 1
                            'right': 0  # x4=1 -> even parity -> 0
                        },
                        'right': {  # x1=0, x2=1, x3=1, need x4=1
                            'split_var': 3,
                            'left': 0,  # x4=0 -> even parity -> 0
                            'right': 1  # x4=1 -> odd parity -> 1
                        }
                    }
                },
                'right': {  # x1 = 1, need even parity of x2,x3,x4
                    'split_var': 1,  # Split on x2
                    'left': {  # x1=1, x2=0, need even parity of x3,x4
                        'split_var': 2,  # Split on x3
                        'left': {  # x1=1, x2=0, x3=0, need x4=0
                            'split_var': 3,
                            'left': 1,  # x4=0 -> odd parity -> 1
                            'right': 0  # x4=1 -> even parity -> 0
                        },
                        'right': {  # x1=1, x2=0, x3=1, need x4=1
                            'split_var': 3,
                            'left': 0,  # x4=0 -> even parity -> 0
                            'right': 1  # x4=1 -> odd parity -> 1
                        }
                    },
                    'right': {  # x1=1, x2=1, need odd parity of x3,x4
                        'split_var': 2,  # Split on x3
                        'left': {  # x1=1, x2=1, x3=0, need x4=1
                            'split_var': 3,
                            'left': 0,  # x4=0 -> even parity -> 0
                            'right': 1  # x4=1 -> odd parity -> 1
                        },
                        'right': {  # x1=1, x2=1, x3=1, need x4=0
                            'split_var': 3,
                            'left': 1,  # x4=0 -> odd parity -> 1
                            'right': 0  # x4=1 -> even parity -> 0
                        }
                    }
                }
            }
            return cls(n_vars, depth=4, domain=domain, tree_spec=tree)
            
        elif tree_type == "asymmetric5":
            # Custom depth-5 asymmetric decision tree over {0,1}^20
            # Function: if x1=0: (x2 AND x3) OR (x4 AND NOT x5)
            #           if x1=1: (x2 OR x3) AND (x4 XOR x5)
            # This is genuinely a decision tree, not a disguised parity
            tree = {
                'split_var': 0,  # Split on x1 (variable 0)
                'left': {  # x1 = 0: (x2 AND x3) OR (x4 AND NOT x5)
                    'split_var': 1,  # Split on x2
                    'left': {  # x1=0, x2=0: check (x4 AND NOT x5)
                        'split_var': 3,  # Split on x4
                        'left': 0,  # x1=0, x2=0, x4=0 -> 0 (both terms false)
                        'right': {  # x1=0, x2=0, x4=1: need NOT x5
                            'split_var': 4,  # Split on x5
                            'left': 1,  # x1=0, x2=0, x4=1, x5=0 -> 1 (x4 AND NOT x5)
                            'right': 0  # x1=0, x2=0, x4=1, x5=1 -> 0
                        }
                    },
                    'right': {  # x1=0, x2=1: check (x3) OR (x4 AND NOT x5)
                        'split_var': 2,  # Split on x3
                        'left': {  # x1=0, x2=1, x3=0: check (x4 AND NOT x5)
                            'split_var': 3,  # Split on x4
                            'left': 0,  # x1=0, x2=1, x3=0, x4=0 -> 0
                            'right': {  # x1=0, x2=1, x3=0, x4=1: need NOT x5
                                'split_var': 4,  # Split on x5
                                'left': 1,  # x1=0, x2=1, x3=0, x4=1, x5=0 -> 1
                                'right': 0  # x1=0, x2=1, x3=0, x4=1, x5=1 -> 0
                            }
                        },
                        'right': 1  # x1=0, x2=1, x3=1 -> 1 (x2 AND x3 is true)
                    }
                },
                'right': {  # x1 = 1: (x2 OR x3) AND (x4 XOR x5)
                    'split_var': 1,  # Split on x2
                    'left': {  # x1=1, x2=0: need x3 AND (x4 XOR x5)
                        'split_var': 2,  # Split on x3
                        'left': 0,  # x1=1, x2=0, x3=0 -> 0 (x2 OR x3 is false)
                        'right': {  # x1=1, x2=0, x3=1: need (x4 XOR x5)
                            'split_var': 3,  # Split on x4
                            'left': {  # x1=1, x2=0, x3=1, x4=0: need x5=1 for XOR
                                'split_var': 4,  # Split on x5
                                'left': 0,  # x1=1, x2=0, x3=1, x4=0, x5=0 -> 0 (XOR is 0)
                                'right': 1  # x1=1, x2=0, x3=1, x4=0, x5=1 -> 1 (XOR is 1)
                            },
                            'right': {  # x1=1, x2=0, x3=1, x4=1: need x5=0 for XOR
                                'split_var': 4,  # Split on x5
                                'left': 1,  # x1=1, x2=0, x3=1, x4=1, x5=0 -> 1 (XOR is 1)
                                'right': 0  # x1=1, x2=0, x3=1, x4=1, x5=1 -> 0 (XOR is 0)
                            }
                        }
                    },
                    'right': {  # x1=1, x2=1: (x2 OR x3) is true, need (x4 XOR x5)
                        'split_var': 3,  # Split on x4
                        'left': {  # x1=1, x2=1, x4=0: need x5=1 for XOR
                            'split_var': 4,  # Split on x5
                            'left': 0,  # x1=1, x2=1, x4=0, x5=0 -> 0 (XOR is 0)
                            'right': 1  # x1=1, x2=1, x4=0, x5=1 -> 1 (XOR is 1)
                        },
                        'right': {  # x1=1, x2=1, x4=1: need x5=0 for XOR
                            'split_var': 4,  # Split on x5
                            'left': 1,  # x1=1, x2=1, x4=1, x5=0 -> 1 (XOR is 1)
                            'right': 0  # x1=1, x2=1, x4=1, x5=1 -> 0 (XOR is 0)
                        }
                    }
                }
            }
            return cls(n_vars, depth=5, domain=domain, tree_spec=tree)
            
        elif tree_type == "fixed_depth5_12vars":
            if n_vars < 12:
                raise ValueError("fixed_depth5_12vars requires n_vars >= 12")

            var_counter = 0
            leaf_counter = 0
            def build_recursive(current_depth):
                nonlocal var_counter, leaf_counter
                if current_depth == 5:
                    leaf_val = leaf_counter % 2
                    leaf_counter += 1
                    return leaf_val

                split_var = var_counter % 12
                var_counter += 1
                
                return {
                    'split_var': split_var,
                    'left': build_recursive(current_depth + 1),
                    'right': build_recursive(current_depth + 1)
                }
            
            tree = build_recursive(0)
            return cls(n_vars, depth=5, domain=domain, tree_spec=tree)

        elif tree_type == "fixed_depth3_12vars":
            if n_vars < 12:
                raise ValueError("fixed_depth3_12vars requires n_vars >= 12")

            var_counter = 0
            leaf_counter = 0
            def build_recursive(current_depth):
                nonlocal var_counter, leaf_counter
                if current_depth == 3:
                    leaf_val = leaf_counter % 2
                    leaf_counter += 1
                    return leaf_val

                split_var = var_counter % 12
                var_counter += 1
                
                return {
                    'split_var': split_var,
                    'left': build_recursive(current_depth + 1),
                    'right': build_recursive(current_depth + 1)
                }
            
            tree = build_recursive(0)
            return cls(n_vars, depth=3, domain=domain, tree_spec=tree)

        elif tree_type == "fixed_depth6_20vars":
            if n_vars < 20:
                raise ValueError("fixed_depth6_20vars requires n_vars >= 20")

            var_counter = 0
            leaf_counter = 0
            def build_recursive(current_depth):
                nonlocal var_counter, leaf_counter
                if current_depth == 6:
                    leaf_val = leaf_counter % 2
                    leaf_counter += 1
                    return leaf_val

                split_var = var_counter % 20
                var_counter += 1
                
                return {
                    'split_var': split_var,
                    'left': build_recursive(current_depth + 1),
                    'right': build_recursive(current_depth + 1)
                }
            
            tree = build_recursive(0)
            return cls(n_vars, depth=6, domain=domain, tree_spec=tree)

        else:
            raise ValueError(f"Unknown tree_type: {tree_type}. Available: 'and4', 'parity4', 'asymmetric5', 'fixed_depth3_12vars', 'fixed_depth5_12vars', 'fixed_depth6_20vars'")
    
    def __repr__(self):
        """Return a readable string representation of the DecisionTreeFunction."""
        return f"DecisionTreeFunction(n_vars={self.n_vars}, depth={self.depth}, domain='{self.domain}', expression='{self.expression}')"


class RandomAlternatingCircuit:
    """Random alternating AND/OR circuit on d = fan_in^L inputs.

    A complete fan-in-m tree with L = log_m(d) layers of gates. Each gate
    takes m inputs from the previous layer chosen by a random perfect
    partition (deterministic given `seed`). Odd layers apply AND, even
    layers apply OR (Sipser-style alternation).

    Each leaf is optionally negated (random polarity). Internally
    everything is computed in {0,1}: AND = prod(a_i), OR = 1 - prod(1 -
    a_i). Bipolar inputs/outputs are converted at the boundary.
    """

    def __init__(self, d: int, n_vars: int, domain: str = "bipolar",
                 seed: int = 42, fan_in: int = 2,
                 leaf_polarity: bool = False):
        if d < fan_in:
            raise ValueError(f"d must be >= fan_in, got d={d}, fan_in={fan_in}")
        # Check d = fan_in^L for some integer L >= 1
        L = 0
        tmp = d
        while tmp > 1:
            if tmp % fan_in != 0:
                raise ValueError(
                    f"d must be fan_in^L for some L, got d={d}, fan_in={fan_in}")
            tmp //= fan_in
            L += 1
        self.d = d
        self.L = L
        self.fan_in = fan_in
        self.n_vars = n_vars
        self.domain = domain
        self.seed = seed
        self.expression = (
            f"AltCircuit_d{d}_L{self.L}_m{fan_in}_seed{seed}"
            + ("_pol" if leaf_polarity else "")
        )

        rng = np.random.RandomState(seed)

        # layers[l] = list of tuples of m indices into layer l-1
        # gate_type[l] = "AND" or "OR"
        self.layers: List[List[Tuple[int, ...]]] = [None]  # index 0 unused
        self.gate_type: List[str] = [""]  # index 0 unused
        for l in range(1, self.L + 1):
            prev_size = d // (fan_in ** (l - 1))
            curr_size = d // (fan_in ** l)
            perm = rng.permutation(prev_size).tolist()
            groups = [tuple(perm[fan_in * i: fan_in * (i + 1)])
                      for i in range(curr_size)]
            self.layers.append(groups)
            self.gate_type.append("AND" if l % 2 == 1 else "OR")

        # Optional random leaf polarity: +1 = identity, -1 = negation.
        if leaf_polarity:
            self.leaf_polarity = rng.choice([-1, 1], size=d).tolist()
        else:
            self.leaf_polarity = [1] * d

        # Pre-compute the leaf indices for each internal node's subtree.
        # _subtree_leaves[(l, idx)] = sorted list of layer-0 indices.
        self._subtree_leaves: Dict[Tuple[int, int], List[int]] = {}
        self._build_subtree_leaves()

    # ------------------------------------------------------------------
    # Tree structure helpers
    # ------------------------------------------------------------------

    def _build_subtree_leaves(self):
        """Compute the set of layer-0 indices feeding each internal node."""
        # Layer 0 nodes are their own leaves.
        for i in range(self.d):
            self._subtree_leaves[(0, i)] = [i]
        for l in range(1, self.L + 1):
            for idx, group in enumerate(self.layers[l]):
                leaves: List[int] = []
                for child in group:
                    leaves.extend(self._subtree_leaves[(l - 1, child)])
                self._subtree_leaves[(l, idx)] = sorted(leaves)

    def get_layer_size(self, layer: int) -> int:
        return self.d // (self.fan_in ** layer)

    def get_hint_count(self) -> int:
        """Number of hints = all internal nodes except the output.

        In a complete fan-in-m tree with L layers:
            sum_{l=1..L-1} d/m^l  = d * (1 - m^{1-L}) / (m - 1)  for m > 1
        Equivalent to (d - fan_in) / (fan_in - 1) for m > 1.
        """
        if self.fan_in == 1:
            return self.L - 1
        # Closed form: for m-ary complete tree, total internal nodes excluding
        # root = (d - fan_in) / (fan_in - 1) when L >= 1.
        total = 0
        for l in range(1, self.L):
            total += self.get_layer_size(l)
        return total

    def subtree_input_indices(self, layer: int, node_idx: int) -> List[int]:
        return self._subtree_leaves[(layer, node_idx)]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def _to_binary(self, x: torch.Tensor) -> torch.Tensor:
        """Convert the first d columns to {0,1} (post-polarity)."""
        data = x[:, :self.d]
        if self.domain == "bipolar":
            bin_data = (1.0 - data) / 2.0  # +1 -> 0, -1 -> 1
        else:
            bin_data = data
        # Apply leaf polarity: flip the bit where polarity == -1.
        # In {0,1}: flipped_bit = 1 - bit when polarity == -1.
        pol = torch.tensor(self.leaf_polarity, device=x.device, dtype=x.dtype)
        pol_mask = (pol < 0).to(x.dtype)  # 1 where we flip, 0 otherwise
        return bin_data * (1 - pol_mask) + (1 - bin_data) * pol_mask

    def _from_binary(self, y_bin: torch.Tensor) -> torch.Tensor:
        if self.domain == "bipolar":
            return 1.0 - 2.0 * y_bin  # 0 -> +1, 1 -> -1
        return y_bin

    @staticmethod
    def _gate_and_m(children: torch.Tensor) -> torch.Tensor:
        """children shape: (batch, num_gates, fan_in)  -> (batch, num_gates)."""
        return torch.prod(children, dim=-1)

    @staticmethod
    def _gate_or_m(children: torch.Tensor) -> torch.Tensor:
        return 1.0 - torch.prod(1.0 - children, dim=-1)

    def _apply_layer(self, layer_values: torch.Tensor, l: int) -> torch.Tensor:
        """Compute values at layer l from layer l-1 values.

        layer_values: (batch, prev_size)
        returns:      (batch, curr_size)  in {0,1}.
        """
        groups = self.layers[l]
        # Gather children: (batch, curr_size, fan_in)
        idx = torch.tensor(groups, device=layer_values.device, dtype=torch.long)
        children = layer_values[:, idx]  # (batch, curr_size, fan_in)
        gate = self._gate_and_m if self.gate_type[l] == "AND" else self._gate_or_m
        return gate(children)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """Evaluate the full circuit output.  x: (batch, n_vars)."""
        values = self._to_binary(x)  # (batch, d)
        for l in range(1, self.L + 1):
            values = self._apply_layer(values, l)
        return self._from_binary(values[:, 0])

    def evaluate_all_nodes(self, x: torch.Tensor) -> Dict[Tuple[int, int], torch.Tensor]:
        """Return original-domain values for every internal node (layers 1..L).

        Keys are (layer, node_index).  Values are tensors of shape (batch,).
        """
        layer_values = self._to_binary(x)
        result: Dict[Tuple[int, int], torch.Tensor] = {}
        for l in range(1, self.L + 1):
            layer_values = self._apply_layer(layer_values, l)
            for idx in range(layer_values.shape[1]):
                result[(l, idx)] = self._from_binary(layer_values[:, idx])
        return result

    def evaluate_node(self, x: torch.Tensor, layer: int, node_idx: int) -> torch.Tensor:
        """Evaluate the subtree rooted at (layer, node_idx).

        This recomputes only the layers below and including `layer`, using
        only the input variables that feed into this subtree.
        """
        if layer == 0:
            data = x[:, :self.d]
            if self.domain == "bipolar":
                return data[:, node_idx]
            return data[:, node_idx]

        # Full forward pass is cheap; just return the requested node.
        all_nodes = self.evaluate_all_nodes(x)
        return all_nodes[(layer, node_idx)]

    def __repr__(self):
        return (f"RandomAlternatingCircuit(d={self.d}, L={self.L}, "
                f"fan_in={self.fan_in}, n_vars={self.n_vars}, "
                f"domain='{self.domain}', seed={self.seed})")


class CircuitSubtreeFunction:
    """Wraps a RandomAlternatingCircuit to evaluate just the subtree
    rooted at a specific node.  Used as a stage target in target-shift."""

    def __init__(self, circuit: RandomAlternatingCircuit,
                 layer: int, node_idx: int):
        self.circuit = circuit
        self.layer = layer
        self.node_idx = node_idx
        self.n_vars = circuit.n_vars
        self.domain = circuit.domain
        input_vars = circuit.subtree_input_indices(layer, node_idx)
        gate = circuit.gate_type[layer] if layer > 0 else "input"
        self.expression = (f"AltCircuit_L{layer}_n{node_idx}_{gate}"
                           f"({len(input_vars)}vars)")

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.circuit.evaluate_node(x, self.layer, self.node_idx)

    def __repr__(self):
        return (f"CircuitSubtreeFunction(layer={self.layer}, node={self.node_idx}, "
                f"expr='{self.expression}')")


class RandomReLUTeacher:
    """Fixed-seed random ReLU MLP used as a target function.

    Teacher architecture:
      x -> Linear(d, width) -> ReLU ->
           Linear(width, width) -> ReLU -> ... (depth times) ->
           Linear(width, 1) -> output

    The teacher has `depth` hidden layers each of size `width`. The
    output of the i-th ReLU (i=1..depth) can be exposed as a hint for
    CoT-style curricula.

    The target is either the raw scalar output ("regression") or its
    sign mapped to bipolar {-1, +1} ("sign"). Input dimension is d;
    the hinted input layout is handled by the distribution, not here.

    Compatible with the existing target-function interface used by
    BooleanFunctionLearner (__call__ returns (batch,) tensor; attributes
    `n_vars`, `domain`, `expression`).
    """

    def __init__(self, d: int, depth: int, width: int, seed: int = 42,
                 domain: str = "bipolar", output: str = "sign",
                 n_vars: Optional[int] = None, device=None):
        if output not in ("sign", "raw"):
            raise ValueError(f"output must be 'sign' or 'raw', got {output!r}")
        if domain != "bipolar":
            raise ValueError("RandomReLUTeacher currently requires bipolar domain")

        self.d = d
        self.depth = depth
        self.width = width
        self.seed = seed
        self.domain = domain
        self.output = output
        self.n_vars = n_vars if n_vars is not None else d
        self.expression = (f"TeacherReLU_d{d}_depth{depth}_width{width}"
                           f"_s{seed}_{output}")

        # Build the network with a fixed seed. Use torch's generator so
        # initial weights are deterministic.
        gen = torch.Generator().manual_seed(seed)
        layers: List[nn.Module] = []
        in_dim = d
        for _ in range(depth):
            lin = nn.Linear(in_dim, width)
            with torch.no_grad():
                # Kaiming init with fixed seed
                nn.init.kaiming_normal_(lin.weight, generator=gen, nonlinearity='relu')
                lin.bias.zero_()
            layers.append(lin)
            layers.append(nn.ReLU())
            in_dim = width
        out_lin = nn.Linear(in_dim, 1)
        with torch.no_grad():
            nn.init.normal_(out_lin.weight, mean=0.0, std=1.0 / math.sqrt(in_dim),
                            generator=gen)
            out_lin.bias.zero_()
        layers.append(out_lin)
        self.network = nn.Sequential(*layers)
        # Freeze the teacher: no training of its params.
        for p in self.network.parameters():
            p.requires_grad = False
        if device is not None:
            self.network = self.network.to(device)
        self.device = device or next(self.network.parameters()).device

    def _data(self, x: torch.Tensor) -> torch.Tensor:
        """Extract the first d columns (the data variables)."""
        return x[:, :self.d]

    @torch.no_grad()
    def _forward_all(self, x: torch.Tensor):
        """Run the teacher and return (raw_output, list_of_hidden_activations).

        hidden_activations[i] is the output of the i-th ReLU (i = 1..depth),
        each of shape (batch, width).
        """
        data = self._data(x)
        # Move teacher to the input's device if needed.
        if next(self.network.parameters()).device != data.device:
            self.network = self.network.to(data.device)
            self.device = data.device
        h = data
        activations: List[torch.Tensor] = []
        linear_idx = 0
        # Sequential contains Linear, ReLU, Linear, ReLU, ..., Linear.
        for module in self.network:
            h = module(h)
            if isinstance(module, nn.ReLU):
                activations.append(h)
        raw = h.squeeze(-1)  # (batch,)
        return raw, activations

    @torch.no_grad()
    def evaluate_layers(self, x: torch.Tensor) -> List[torch.Tensor]:
        """Return the list of ReLU-layer activations for x."""
        _raw, acts = self._forward_all(x)
        return acts

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        raw, _acts = self._forward_all(x)
        if self.output == "sign":
            # Map 0 to +1 to avoid NaN-like behaviour.
            s = torch.sign(raw)
            s[s == 0] = 1.0
            return s
        return raw

    def __repr__(self):
        return (f"RandomReLUTeacher(d={self.d}, depth={self.depth}, "
                f"width={self.width}, seed={self.seed}, output={self.output!r})")


class BooleanDistribution:
    """Handles various distributions over Boolean domains."""

    def __init__(self, n_vars: int, domain: str = "bipolar", device: torch.device = None):
        self.n_vars = n_vars
        self.domain = domain
        self.device = device or torch.device('cpu')
        
    def uniform(self) -> 'UniformBooleanDistribution':
        """Create uniform distribution over the Boolean hypercube."""
        return UniformBooleanDistribution(self.n_vars, self.domain, device=self.device)
    
    def mixture(self, distributions: List['BaseBooleanDistribution'], 
                weights: List[float]) -> 'MixtureBooleanDistribution':
        """Create mixture of distributions."""
        return MixtureBooleanDistribution(distributions, weights)
    
    def point_set(self, points: List[List[int]], name: str = "PointSet") -> 'PointSetBooleanDistribution':
        """Create uniform distribution over a set of points."""
        return PointSetBooleanDistribution(points, self.domain, name=name, device=self.device)

    def weighted_point_set(self, points: List[List[int]], weights: List[float],
                           name: str = "WeightedPointSet") -> 'WeightedPointSetBooleanDistribution':
        """Create weighted distribution over a set of unique points."""
        return WeightedPointSetBooleanDistribution(points, weights, self.domain, name=name, device=self.device)

    def sparse_na_mq(self, r: int, seed: int = 42, name: str = None) -> 'SparseNAMQDistribution':
        """Create sparse NA-MQ point set distribution (binary domain only)."""
        return SparseNAMQDistribution(self.n_vars, r, seed=seed, name=name, device=self.device)

    def parity_support(self, parity_var_indices: List[int], name: str = "ParitySupport") -> 'ParitySupportDistribution':
        """Create a distribution fixed on a subset of variables and uniform on the rest."""
        return ParitySupportDistribution(self.n_vars, self.domain, parity_var_indices, name=name, device=self.device)
    
    def hamming_weight(self, target_weight: int, name: str = "HammingWeight") -> 'HammingWeightDistribution':
        """Create uniform distribution over vectors with specific Hamming weight."""
        return HammingWeightDistribution(self.n_vars, self.domain, target_weight, name=name, device=self.device)
    
    def product_radamacher(self, prob_positive: float, name: str = "ProductRadamacher") -> 'ProductRadamacherDistribution':
        """Create product of independent Radamacher distributions with custom probability."""
        return ProductRadamacherDistribution(self.n_vars, self.domain, prob_positive, name=name, device=self.device)

    def hadamard(self, name: str = "Hadamard") -> 'HadamardDistribution':
        """Create a uniform distribution over the rows of a Hadamard matrix."""
        return HadamardDistribution(self.n_vars, self.domain, name=name, device=self.device)
    
    def random_product(self, bias_range: float = 0.1, seed: int = None, name: str = "RandomProduct") -> 'RandomProductDistribution':
        """Create a fixed random product distribution with random biases."""
        return RandomProductDistribution(self.n_vars, self.domain, bias_range, seed=seed, name=name, device=self.device)
    
    def random_projection(self, T: int, t: int, b: int, seed: int = None, name: str = "RandomProjection") -> 'RandomProjectionDistribution':
        """Create a random projection distribution with T matrices and t bias vectors of dimension b."""
        return RandomProjectionDistribution(self.n_vars, self.domain, T, t, b, seed=seed, name=name, device=self.device)
    
    def right_curriculum(self, d: int, curriculum_stage: int = 0, name: str = "RightCurriculum",
                         max_hint_degree: int = None,
                         num_hints: int = None,
                         include_separator: bool = True,
                         removed_hint_mode: str = "neutral") -> 'RightCurriculumDistribution':
        """
        Create a right curriculum distribution.

        Args:
            d: Number of data variables.
            curriculum_stage: Stage (0 = all hints, max_hint_degree = no hints).
            name: Name for the distribution.
            max_hint_degree: Highest hint degree present (defaults: d-1 legacy,
                num_hints for compact).
            num_hints: If set, use compact layout with exactly num_hints hint
                slots (no always-neutral trailing slots).
                n_vars = d + (1 if include_separator else 0) + num_hints.
            include_separator: Include neutral separator slot at position d.
                Default True (legacy). Compact layout may set False.
            removed_hint_mode: "neutral" (default) or "random".
        """
        if num_hints is not None:
            expected_n_vars = d + (1 if include_separator else 0) + num_hints
        else:
            expected_n_vars = 2 * d
        if self.n_vars != expected_n_vars:
            raise ValueError(f"BooleanDistribution was initialized with n_vars={self.n_vars}, "
                             f"but right_curriculum with d={d}, num_hints={num_hints}, "
                             f"include_separator={include_separator} requires n_vars={expected_n_vars}")
        return RightCurriculumDistribution(d, curriculum_stage, self.domain, name=name,
                                           device=self.device,
                                           max_hint_degree=max_hint_degree,
                                           num_hints=num_hints,
                                           include_separator=include_separator,
                                           removed_hint_mode=removed_hint_mode)


class BaseBooleanDistribution:
    """Base class for Boolean distributions."""
    
    def __init__(self, n_vars: int, domain: str = "bipolar", name: str = "BaseDistribution", device: torch.device = None):
        self.n_vars = n_vars
        self.domain = domain
        self.name = name
        self._device = device or torch.device('cpu')
    
    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device
    
    @device.setter
    def device(self, new_device):
        """Set the device for this distribution."""
        self._device = new_device
        
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample from the distribution."""
        raise NotImplementedError
        
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """Compute log probability of samples."""
        raise NotImplementedError
        
    def all_points(self) -> torch.Tensor:
        """Return all points in the support (for finite distributions)."""
        if self.domain == "bipolar":
            values = [-1, 1]
        else:
            values = [0, 1]
        
        points = list(itertools.product(values, repeat=self.n_vars))
        return torch.tensor(points, dtype=torch.float32, device=self.device)
    
    def __repr__(self):
        """Return a readable string representation of the distribution."""
        return f"{self.__class__.__name__}(n_vars={self.n_vars}, domain='{self.domain}', name='{self.name}')"


class UniformBooleanDistribution(BaseBooleanDistribution):
    """Uniform distribution over Boolean hypercube."""
    
    def __init__(self, n_vars: int, domain: str = "bipolar", device: torch.device = None):
        super().__init__(n_vars, domain, name="Uniform", device=device)
        
    def sample(self, n_samples: int) -> torch.Tensor:
        if self.domain == "bipolar":
            return torch.randint(0, 2, (n_samples, self.n_vars), device=self.device).float() * 2 - 1
        else:
            return torch.randint(0, 2, (n_samples, self.n_vars), device=self.device).float()
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        # Uniform over 2^n points
        return torch.full((x.shape[0],), -self.n_vars * np.log(2), device=self.device)


class MixtureBooleanDistribution(BaseBooleanDistribution):
    """Mixture of Boolean distributions."""
    
    def __init__(self, distributions: List[BaseBooleanDistribution], weights: List[float]):
        # Use device from first distribution, or CPU if not available
        device = getattr(distributions[0], 'device', torch.device('cpu'))
        name = f"Mixture({', '.join([f'{w}*{d.name}' for w, d in zip(weights, distributions)])})"
        super().__init__(distributions[0].n_vars, distributions[0].domain, name=name, device=device)
        self.distributions = distributions
        self.weights = torch.tensor(weights, device=self.device)
        self.weights = self.weights / self.weights.sum()  # Normalize
    
    @property
    def device(self):
        """Get the device for this mixture distribution."""
        return self._device
    
    @device.setter
    def device(self, new_device):
        """Set the device for this mixture distribution and all its components."""
        self._device = new_device
        # Propagate device to all component distributions
        for dist in self.distributions:
            dist.device = new_device
        # Move weights tensor to new device
        self.weights = self.weights.to(new_device)
        
    def sample(self, n_samples: int) -> torch.Tensor:
        # Sample which component for each sample
        component_indices = torch.multinomial(self.weights, n_samples, replacement=True)
        
        samples = []
        for i in range(len(self.distributions)):
            n_from_component = (component_indices == i).sum().item()
            if n_from_component > 0:
                component_samples = self.distributions[i].sample(n_from_component)
                samples.append(component_samples)
        
        # Shuffle to randomize order
        all_samples = torch.cat(samples, dim=0)
        # Ensure the permutation tensor is on the same device as all_samples
        perm = torch.randperm(n_samples, device=all_samples.device)
        return all_samples[perm]

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples for mixture distribution.
        P(x) = sum_i w_i * P_i(x)
        """
        batch_size = x.shape[0]
        
        # Compute log probabilities for each component
        component_log_probs = []
        for dist in self.distributions:
            try:
                comp_log_probs = dist.log_prob(x)
                component_log_probs.append(comp_log_probs)
            except NotImplementedError:
                # If a component doesn't implement log_prob, fall back to empirical
                raise NotImplementedError(f"Component {dist.__class__.__name__} doesn't implement log_prob")
        
        # Stack component log probabilities: shape (n_components, batch_size)
        component_log_probs = torch.stack(component_log_probs, dim=0)
        
        # Convert weights to log space and add component dimension
        log_weights = torch.log(self.weights).unsqueeze(1)  # Shape: (n_components, 1)
        
        # Add log weights to component log probabilities
        weighted_log_probs = component_log_probs + log_weights  # Broadcasting
        
        # Use logsumexp to compute log(sum(w_i * P_i(x))) = log(sum(exp(log(w_i) + log(P_i(x)))))
        mixture_log_probs = torch.logsumexp(weighted_log_probs, dim=0)
        
        return mixture_log_probs


class PointSetBooleanDistribution(BaseBooleanDistribution):
    """Uniform distribution over a specific set of points."""

    def __init__(self, points: List[List[int]], domain: str = "bipolar", name: str = "PointSet", device: torch.device = None):
        super().__init__(len(points[0]), domain, name=name, device=device)
        self.points = torch.tensor(points, dtype=torch.float32, device=self.device)

    @BaseBooleanDistribution.device.setter
    def device(self, new_device):
        self._device = new_device
        self.points = self.points.to(new_device)

    def sample(self, n_samples: int) -> torch.Tensor:
        indices = torch.randint(0, len(self.points), (n_samples,), device=self.device)
        return self.points[indices]


class WeightedPointSetBooleanDistribution(BaseBooleanDistribution):
    """Weighted distribution over a finite set of unique points.

    Each point p_i has weight w_i >= 0. Sampling draws point p_i
    with probability w_i / sum(w_j).
    """

    def __init__(self, points: List[List[int]], weights: List[float],
                 domain: str = "bipolar", name: str = "WeightedPointSet",
                 device: torch.device = None):
        super().__init__(len(points[0]), domain, name=name, device=device)
        self.points = torch.tensor(points, dtype=torch.float32, device=self.device)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        self.weights = self.weights / self.weights.sum()  # normalize

    @BaseBooleanDistribution.device.setter
    def device(self, new_device):
        self._device = new_device
        self.points = self.points.to(new_device)
        self.weights = self.weights.to(new_device)

    def sample(self, n_samples: int) -> torch.Tensor:
        indices = torch.multinomial(self.weights, n_samples, replacement=True)
        return self.points[indices]


class SparseNAMQDistribution(BaseBooleanDistribution):
    """Sparse NA-MQ point set distribution for binary domain {0,1}^d.

    Generates a weighted point set S parameterized by sparsity r:
      m = ceil(log2(r)) + 1
      t = N = 10 * r * max(ceil(log2(r)), 1)

    For each round j=1..N:
      - Sample B_j (m random points in {0,1}^d) and X_j (t random points)
      - For every z in {0,1}^m, compute shift v_z = XOR of {B_j[i] : z_i=1}
      - Add {x XOR v_z : x in X_j} to S for all z
      - Add X_j to S
    Also adds standard basis vectors e_1..e_d and origin 0^d.

    Duplicates are aggregated: unique points get weight proportional to multiplicity.
    Sampling draws from unique points according to these weights.
    """

    def __init__(self, n_vars: int, r: int, seed: int = 42,
                 name: str = None, device: torch.device = None):
        if name is None:
            name = f"SparseNAMQ_r{r}"
        super().__init__(n_vars, "binary", name=name, device=device)
        self.r = r
        self.seed = seed

        # Generate the point set and deduplicate
        unique_points, weights = self._generate_point_set()
        self.points = torch.tensor(unique_points, dtype=torch.float32, device=self.device)
        self.weights = torch.tensor(weights, dtype=torch.float32, device=self.device)
        self.num_unique = len(unique_points)

    def _generate_point_set(self):
        """Generate and deduplicate the sparse NA-MQ point set."""
        rng = np.random.RandomState(self.seed)
        d = self.n_vars
        r = self.r

        ceil_log_r = math.ceil(math.log2(r)) if r >= 2 else 0
        m = ceil_log_r + 1
        t = 10 * r * max(ceil_log_r, 1)
        N = t

        # Accumulate all points as tuples for counting
        all_points = []

        # Step (b): standard basis vectors + origin
        all_points.append((0,) * d)
        for i in range(d):
            e_i = [0] * d
            e_i[i] = 1
            all_points.append(tuple(e_i))

        # Steps (a) and (c) for each round
        num_z = 2 ** m
        for j in range(N):
            # Sample B_j: m random points in {0,1}^d
            B_j = rng.randint(0, 2, size=(m, d))

            # Sample X_j: t random points in {0,1}^d
            X_j = rng.randint(0, 2, size=(t, d))

            # Precompute shift vectors v_z for all z in {0,1}^m
            # v_z = XOR of { B_j[i] : z_i = 1 }
            shifts = np.zeros((num_z, d), dtype=np.int64)
            for z_int in range(num_z):
                v_z = np.zeros(d, dtype=np.int64)
                for i in range(m):
                    if (z_int >> i) & 1:
                        v_z ^= B_j[i]
                shifts[z_int] = v_z

            # Step (a): for each z, add x XOR v_z for all x in X_j
            for z_int in range(num_z):
                shifted = X_j ^ shifts[z_int][np.newaxis, :]
                for row in shifted:
                    all_points.append(tuple(row))

            # Step (c): X_j itself (z=0 duplicates, will be aggregated)
            for row in X_j:
                all_points.append(tuple(row))

        # Deduplicate and compute weights
        counts = Counter(all_points)
        total = len(all_points)
        unique_points = [list(k) for k in counts.keys()]
        weights = [c / total for c in counts.values()]

        return unique_points, weights

    @BaseBooleanDistribution.device.setter
    def device(self, new_device):
        self._device = new_device
        self.points = self.points.to(new_device)
        self.weights = self.weights.to(new_device)

    def sample(self, n_samples: int) -> torch.Tensor:
        indices = torch.multinomial(self.weights, n_samples, replacement=True)
        return self.points[indices]


class ParitySupportDistribution(BaseBooleanDistribution):
    """
    A distribution where a subset of variables are fixed to be all +1 or all -1,
    and the rest are uniform.
    """
    def __init__(self, n_vars: int, domain: str, parity_var_indices: List[int], name: str = "ParitySupport", device: torch.device = None):
        super().__init__(n_vars, domain, name=name, device=device)
        if domain != "bipolar":
            raise NotImplementedError("ParitySupportDistribution is only implemented for the bipolar domain.")
        self.parity_var_indices = sorted(parity_var_indices)
        self.uniform_var_indices = sorted(list(set(range(n_vars)) - set(self.parity_var_indices)))

    def sample(self, n_samples: int) -> torch.Tensor:
        samples = torch.zeros(n_samples, self.n_vars, device=self.device)

        # Assign uniform part
        n_uniform_vars = len(self.uniform_var_indices)
        if n_uniform_vars > 0:
            uniform_samples = torch.randint(0, 2, (n_samples, n_uniform_vars), device=self.device).float() * 2 - 1
            samples[:, self.uniform_var_indices] = uniform_samples

        # Assign parity part
        n_half = n_samples // 2
        samples[:n_half, self.parity_var_indices] = 1.0
        samples[n_half:, self.parity_var_indices] = -1.0

        # Shuffle to mix the all-ones and all-zeros cases
        # Ensure the permutation tensor is on the same device as samples
        perm = torch.randperm(n_samples, device=samples.device)
        return samples[perm]

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        For ParitySupportDistribution:
        - Parity variables must be either all +1 or all -1
        - Uniform variables are uniform over {-1, +1}
        - Probability is 0.5 * (0.5)^(n_uniform_vars) for valid configurations
        """
        batch_size = x.shape[0]
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        # Check if samples are valid (parity variables all +1 or all -1)
        if len(self.parity_var_indices) > 0:
            parity_values = x[:, self.parity_var_indices]  # Shape: (batch_size, n_parity_vars)
            
            # Check if all parity variables are +1 for each sample
            all_positive = torch.all(parity_values == 1, dim=1)
            # Check if all parity variables are -1 for each sample  
            all_negative = torch.all(parity_values == -1, dim=1)
            
            # Valid samples have parity variables either all +1 or all -1
            valid_samples = all_positive | all_negative
        else:
            # If no parity variables, all samples are valid
            valid_samples = torch.ones(batch_size, dtype=torch.bool, device=self.device)
        
        # For valid samples, compute log probability
        n_uniform_vars = len(self.uniform_var_indices)
        if n_uniform_vars > 0:
            # Probability is 0.5 (for parity choice) * (0.5)^n_uniform_vars
            # Log probability is log(0.5) + n_uniform_vars * log(0.5) = -(1 + n_uniform_vars) * log(2)
            log_prob_value = -(1 + n_uniform_vars) * np.log(2)
        else:
            # Only parity variables, probability is 0.5
            log_prob_value = -np.log(2)
        
        log_probs[valid_samples] = log_prob_value
        
        return log_probs


class HammingWeightDistribution(BaseBooleanDistribution):
    """
    Uniform distribution over all vectors with a specific Hamming weight.
    For binary domain: vectors with exactly k ones.
    For bipolar domain: vectors with exactly k variables equal to +1.
    """
    def __init__(self, n_vars: int, domain: str, target_weight: int, name: str = "HammingWeight", device: torch.device = None):
        super().__init__(n_vars, domain, name=f"{name}_k{target_weight}", device=device)
        self.target_weight = target_weight
        
        if target_weight < 0 or target_weight > n_vars:
            raise ValueError(f"target_weight ({target_weight}) must be between 0 and n_vars ({n_vars})")
        
        # Pre-compute all valid points for efficiency
        self._valid_points = self._generate_valid_points()
        
    def _generate_valid_points(self):
        """Generate all points with the target Hamming weight."""
        valid_points = []
        
        if self.domain == "binary":
            # For binary domain {0,1}, we want exactly target_weight 1s
            from itertools import combinations
            
            # Choose which positions should be 1
            for positions in combinations(range(self.n_vars), self.target_weight):
                point = [0] * self.n_vars
                for pos in positions:
                    point[pos] = 1
                valid_points.append(point)
                
        else:  # bipolar domain
            # For bipolar domain {-1,1}, we want exactly target_weight +1s
            from itertools import combinations
            
            # Choose which positions should be +1, rest are -1
            for positions in combinations(range(self.n_vars), self.target_weight):
                point = [-1] * self.n_vars
                for pos in positions:
                    point[pos] = 1
                valid_points.append(point)
        
        return torch.tensor(valid_points, dtype=torch.float32, device=self.device)
    
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample uniformly from vectors with target Hamming weight."""
        if len(self._valid_points) == 0:
            raise ValueError(f"No valid points for Hamming weight {self.target_weight}")
        
        indices = torch.randint(0, len(self._valid_points), (n_samples,), device=self.device)
        return self._valid_points[indices]
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        Returns log(1/|valid_set|) for valid samples, -inf for invalid ones.
        """
        batch_size = x.shape[0]
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        # Check which samples have the correct Hamming weight
        if self.domain == "binary":
            # Count number of 1s in each sample
            hamming_weights = torch.sum(x, dim=1)
        else:  # bipolar
            # Count number of +1s in each sample
            hamming_weights = torch.sum((x == 1).float(), dim=1)
        
        # Valid samples have exactly the target weight
        valid_mask = (hamming_weights == self.target_weight)
        
        # For valid samples, assign uniform probability
        n_valid_points = len(self._valid_points)
        if n_valid_points > 0:
            log_prob_value = -np.log(n_valid_points)
            log_probs[valid_mask] = log_prob_value
        
        return log_probs
    
    def all_points(self) -> torch.Tensor:
        """Return all points in the support."""
        return self._valid_points.clone()

    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device

    @device.setter
    def device(self, new_device):
        """Set the device for this distribution and move tensors to the new device."""
        self._device = new_device
        if hasattr(self, '_valid_points'):
            self._valid_points = self._valid_points.to(new_device)


class ProductRadamacherDistribution(BaseBooleanDistribution):
    """
    Product of independent Radamacher distributions where each coordinate is +1 with 
    probability prob_positive and -1 with probability (1-prob_positive).
    
    For the user's specification: Rad(1-1/n)^n means each coordinate is +1 with 
    probability (1-1/n) and -1 with probability 1/n.
    """
    def __init__(self, n_vars: int, domain: str, prob_positive: float, name: str = "ProductRadamacher", device: torch.device = None):
        super().__init__(n_vars, domain, name=f"{name}_p{prob_positive:.3f}", device=device)
        
        if domain != "bipolar":
            raise NotImplementedError("ProductRadamacherDistribution is only implemented for the bipolar domain.")
        
        if not (0 <= prob_positive <= 1):
            raise ValueError(f"prob_positive ({prob_positive}) must be between 0 and 1")
        
        self.prob_positive = prob_positive
        self.prob_negative = 1.0 - prob_positive
        
    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device
    
    @device.setter
    def device(self, new_device):
        """Set the device for this distribution."""
        self._device = new_device
        
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample from the product Radamacher distribution."""
        # Generate random values in [0,1)
        rand_vals = torch.rand(n_samples, self.n_vars, device=self.device)
        
        # For each coordinate: +1 if rand < prob_positive, else -1
        samples = torch.where(rand_vals < self.prob_positive, 
                            torch.ones_like(rand_vals), 
                            -torch.ones_like(rand_vals))
        
        return samples
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        For each coordinate: P(x_i = +1) = prob_positive, P(x_i = -1) = prob_negative
        Since coordinates are independent: P(x) = ∏_i P(x_i)
        log P(x) = ∑_i log P(x_i)
        """
        batch_size = x.shape[0]
        
        # Check that all values are either +1 or -1 (valid for bipolar domain)
        valid_mask = torch.all((x == 1) | (x == -1), dim=1)
        
        # Initialize log probabilities
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        if valid_mask.any():
            # For valid samples, compute log probability
            valid_samples = x[valid_mask]
            
            # Count number of +1s and -1s for each sample
            num_positive = torch.sum(valid_samples == 1, dim=1).float()
            num_negative = torch.sum(valid_samples == -1, dim=1).float()
            
            # Log probability = num_positive * log(prob_positive) + num_negative * log(prob_negative)
            log_prob_positive = np.log(self.prob_positive) if self.prob_positive > 0 else float('-inf')
            log_prob_negative = np.log(self.prob_negative) if self.prob_negative > 0 else float('-inf')
            
            valid_log_probs = num_positive * log_prob_positive + num_negative * log_prob_negative
            log_probs[valid_mask] = valid_log_probs
        
        return log_probs


class RandomProductDistribution(BaseBooleanDistribution):
    """
    A fixed random product distribution where each coordinate has a random bias.
    Similar to Code Juntas' approach with random biases for each coordinate.
    Each coordinate i is +1 with probability (0.5 + bias_i) and -1 with probability (0.5 - bias_i).
    The biases are fixed once generated (using a seed for reproducibility).
    """
    def __init__(self, n_vars: int, domain: str, bias_range: float = 0.1, seed: int = None, name: str = "RandomProduct", device: torch.device = None):
        super().__init__(n_vars, domain, name=f"{name}_bias{bias_range:.3f}", device=device)
        
        if domain != "bipolar":
            raise NotImplementedError("RandomProductDistribution is only implemented for the bipolar domain.")
        
        if not (0 <= bias_range <= 0.5):
            raise ValueError(f"bias_range ({bias_range}) must be between 0 and 0.5")
        
        self.bias_range = bias_range
        
        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        # Generate random biases for each coordinate
        # Each bias is in [-bias_range, bias_range]
        self.biases = torch.rand(n_vars, device=self.device) * 2 * bias_range - bias_range
        
        # Convert biases to probabilities: prob_positive = 0.5 + bias
        self.prob_positive = 0.5 + self.biases
        self.prob_negative = 1.0 - self.prob_positive
        
        # Ensure probabilities are valid
        self.prob_positive = torch.clamp(self.prob_positive, 0.0, 1.0)
        self.prob_negative = 1.0 - self.prob_positive
        
    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device
    
    @device.setter
    def device(self, new_device):
        """Set the device for this distribution."""
        self._device = new_device
        self.biases = self.biases.to(new_device)
        self.prob_positive = self.prob_positive.to(new_device)
        self.prob_negative = self.prob_negative.to(new_device)
        
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample from the random product distribution."""
        # Generate random values in [0,1) for each coordinate
        rand_vals = torch.rand(n_samples, self.n_vars, device=self.device)
        
        # For each coordinate: +1 if rand < prob_positive, else -1
        samples = torch.where(rand_vals < self.prob_positive.unsqueeze(0), 
                            torch.ones_like(rand_vals), 
                            -torch.ones_like(rand_vals))
        
        return samples
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        For each coordinate i: P(x_i = +1) = prob_positive[i], P(x_i = -1) = prob_negative[i]
        Since coordinates are independent: P(x) = ∏_i P(x_i)
        log P(x) = ∑_i log P(x_i)
        """
        batch_size = x.shape[0]
        
        # Check that all values are either +1 or -1 (valid for bipolar domain)
        valid_mask = torch.all((x == 1) | (x == -1), dim=1)
        
        # Initialize log probabilities
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        if valid_mask.any():
            # For valid samples, compute log probability
            valid_samples = x[valid_mask]
            
            # For each coordinate, compute log probability
            log_prob_positive = torch.log(self.prob_positive + 1e-10)  # Add small epsilon to avoid log(0)
            log_prob_negative = torch.log(self.prob_negative + 1e-10)
            
            # Compute log probabilities for each sample
            positive_mask = (valid_samples == 1)
            negative_mask = (valid_samples == -1)
            
            # Sum log probabilities across coordinates for each sample
            valid_log_probs = torch.sum(
                positive_mask.float() * log_prob_positive.unsqueeze(0) + 
                negative_mask.float() * log_prob_negative.unsqueeze(0), 
                dim=1
            )
            
            log_probs[valid_mask] = valid_log_probs
        
        return log_probs


class HadamardDistribution(BaseBooleanDistribution):
    """
    Uniform distribution over the rows of a Sylvester-Hadamard matrix of order n_vars.
    Requires n_vars to be a power of 2.
    The support of the distribution is the set of n_vars rows, which are orthogonal vectors.
    """
    def __init__(self, n_vars: int, domain: str, name: str = "Hadamard", device: torch.device = None):
        super().__init__(n_vars, domain, name=name, device=device)
        
        if domain != "bipolar":
            raise NotImplementedError("HadamardDistribution is only implemented for the bipolar domain.")
        
        if (n_vars & (n_vars - 1) != 0) or n_vars == 0:
            raise ValueError(f"n_vars ({n_vars}) must be a power of 2 for HadamardDistribution.")
            
        from scipy.linalg import hadamard
        
        # Generate Hadamard matrix and convert to tensor
        self._rows = torch.tensor(hadamard(n_vars), dtype=torch.float32, device=self.device)

    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device

    @device.setter
    def device(self, new_device):
        """Set the device for this distribution and move tensors to the new device."""
        self._device = new_device
        if hasattr(self, '_rows'):
            self._rows = self._rows.to(new_device)
            
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample uniformly from the rows of the Hadamard matrix."""
        indices = torch.randint(0, self.n_vars, (n_samples,), device=self.device)
        return self._rows[indices]

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        Returns log(1/n_vars) for valid samples (rows of Hadamard matrix), -inf for others.
        """
        batch_size = x.shape[0]
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        # Check which samples are in the set of rows
        # This is expensive for large batches. A faster way is to check for membership.
        # Create a set of tuples for quick lookups.
        row_tuples = {tuple(row.tolist()) for row in self._rows}
        
        for i in range(batch_size):
            sample_tuple = tuple(x[i].tolist())
            if sample_tuple in row_tuples:
                log_probs[i] = -np.log(self.n_vars)
                
        return log_probs

    def all_points(self) -> torch.Tensor:
        """Return all points in the support (the rows of the Hadamard matrix)."""
        return self._rows.clone()


class RandomProjectionDistribution(BaseBooleanDistribution):
    """
    Random projection distribution that generates a support set from random projections.
    
    Given parameters T, t, b:
    1) Takes T random matrices R_1,...,R_T ∈ {0,1}^{b×n} with iid random fair bits
    2) Takes t random vectors b_1,...,b_t ∈ {0,1}^n with iid random fair bits  
    3) For all p ∈ {0,1}^b, computes the set X = {pR_i + b^j} and takes uniform distribution over X
    
    The support set contains all vectors of the form pR_i + b^j where:
    - p ranges over all vectors in {0,1}^b
    - i ranges from 1 to T 
    - j ranges from 1 to t
    """
    def __init__(self, n_vars: int, domain: str, T: int, t: int, b: int, seed: int = None, 
                 name: str = "RandomProjection", device: torch.device = None):
        super().__init__(n_vars, domain, name=f"{name}_T{T}_t{t}_b{b}", device=device)
        
        if domain not in ["binary", "bipolar"]:
            raise ValueError(f"Domain '{domain}' not supported. Must be 'binary' or 'bipolar'.")
        
        if T <= 0 or t <= 0 or b <= 0:
            raise ValueError(f"T ({T}), t ({t}), and b ({b}) must all be positive.")
        
        if b > n_vars:
            raise ValueError(f"b ({b}) cannot be larger than n_vars ({n_vars}).")
        
        self.T = T
        self.t = t  
        self.b = b
        
        # Set seed for reproducibility
        if seed is not None:
            torch.manual_seed(seed)
            np.random.seed(seed)
        
        # Generate T random matrices R_i ∈ {0,1}^{b×n}
        self.R_matrices = torch.randint(0, 2, (T, b, n_vars), dtype=torch.float32, device=self.device)
        
        # Generate t random bias vectors b_j ∈ {0,1}^n  
        self.bias_vectors = torch.randint(0, 2, (t, n_vars), dtype=torch.float32, device=self.device)
        
        # Generate all possible p ∈ {0,1}^b
        p_values = list(itertools.product([0, 1], repeat=b))
        self.p_vectors = torch.tensor(p_values, dtype=torch.float32, device=self.device)  # Shape: (2^b, b)
        
        # Compute the support set X = {pR_i + b^j}
        self._compute_support_set()
        
    def _compute_support_set(self):
        """Compute the support set X = {pR_i + b^j} for all combinations."""
        support_vectors = []
        
        # For each p ∈ {0,1}^b
        for p in self.p_vectors:
            # For each matrix R_i  
            for i in range(self.T):
                # Compute pR_i
                pR_i = torch.matmul(p, self.R_matrices[i])  # Shape: (n_vars,)
                
                # For each bias vector b^j
                for j in range(self.t):
                    # Compute pR_i + b^j (mod 2 for binary operations)
                    x = (pR_i + self.bias_vectors[j]) % 2
                    support_vectors.append(x)
        
        # Stack all support vectors and remove duplicates
        if support_vectors:
            all_vectors = torch.stack(support_vectors)
            # Convert to set of tuples to remove duplicates, then back to tensor
            unique_tuples = set()
            for vec in all_vectors:
                unique_tuples.add(tuple(vec.tolist()))
            
            # Convert back to tensor in binary domain first
            self._support_points = torch.tensor(list(unique_tuples), dtype=torch.float32, device=self.device)
        else:
            self._support_points = torch.empty((0, self.n_vars), dtype=torch.float32, device=self.device)
        
        # Convert to bipolar domain if needed (2*x - 1 maps {0,1} -> {-1,1})
        if self.domain == "bipolar":
            self._support_points = 2 * self._support_points - 1
            
        self.support_size = len(self._support_points)
    
    @property
    def device(self):
        """Get the device for this distribution."""
        return self._device
    
    @device.setter
    def device(self, new_device):
        """Set the device for this distribution and move tensors to the new device."""
        self._device = new_device
        if hasattr(self, 'R_matrices'):
            self.R_matrices = self.R_matrices.to(new_device)
        if hasattr(self, 'bias_vectors'):
            self.bias_vectors = self.bias_vectors.to(new_device)
        if hasattr(self, 'p_vectors'):
            self.p_vectors = self.p_vectors.to(new_device)
        if hasattr(self, '_support_points'):
            self._support_points = self._support_points.to(new_device)
    
    def sample(self, n_samples: int) -> torch.Tensor:
        """Sample uniformly from the support set."""
        if self.support_size == 0:
            raise ValueError("Support set is empty, cannot sample.")
        
        indices = torch.randint(0, self.support_size, (n_samples,), device=self.device)
        return self._support_points[indices]
    
    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute log probability of samples.
        Returns log(1/|support|) for valid samples, -inf for others.
        """
        batch_size = x.shape[0]
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        
        if self.support_size == 0:
            return log_probs
        
        # Create a set of tuples for quick lookups
        support_tuples = {tuple(point.tolist()) for point in self._support_points}
        
        for i in range(batch_size):
            sample_tuple = tuple(x[i].tolist())
            if sample_tuple in support_tuples:
                log_probs[i] = -np.log(self.support_size)
        
        return log_probs
    
    def all_points(self) -> torch.Tensor:
        """Return all points in the support set."""
        return self._support_points.clone()


class RightCurriculumDistribution(BaseBooleanDistribution):
    """
    Distribution for right curriculum learning experiment.

    Two layouts are supported:

    Legacy layout (num_hints=None, include_separator=True, n_vars = 2d):
      positions 0..d-1     = data variables x_1,...,x_d
      position  d          = separator (always neutral)
      positions d+1..2d-1  = hint slots (always-neutral beyond max_hint_degree)
      Hint at position d+i = prefix product/XOR of x_1..x_i, for i=1..d-1.
      Stages run 0..max_hint_degree (default max_hint_degree = d-1).

    Compact layout (num_hints set, n_vars = d + (1 if include_separator else 0) + num_hints):
      positions 0..d-1                 = data variables x_1,...,x_d
      position  d (if include_separator) = separator
      next num_hints positions         = hints h_1..h_{num_hints}
      Hint h_i = prefix product/XOR of x_1..x_i.
      Stages run 0..num_hints. Stage k removes the top k hints (right-to-left).
      No always-neutral trailing slots.

    Removed-hint behavior is controlled by removed_hint_mode:
      "neutral" : removed hints set to +1 (bipolar) / 0 (binary) [default, legacy]
      "random"  : removed hints set to iid uniform domain values

    NOTE: f(x) = x_1*...*x_d is NOT included as a hint.
    """

    def __init__(self, d: int, curriculum_stage: int = 0, domain: str = "bipolar",
                 name: str = "RightCurriculum", device: torch.device = None,
                 max_hint_degree: int = None,
                 num_hints: int = None,
                 include_separator: bool = True,
                 removed_hint_mode: str = "neutral"):
        """
        Args:
            d: Number of data variables.
            curriculum_stage: Current stage (0 = all hints, higher = fewer hints).
            max_hint_degree: Highest hint degree present. In legacy layout, slots
                beyond this stay neutral. In compact layout, must equal num_hints
                (or be None to default to num_hints).
            num_hints: If set, use compact layout with exactly num_hints hint slots.
                n_vars = d + (1 if include_separator else 0) + num_hints.
            include_separator: Whether to include a neutral separator slot at
                position d. Default True (legacy). Set False for compact layout
                without separator.
            removed_hint_mode: "neutral" (default) or "random".
        """
        if removed_hint_mode not in ("neutral", "random"):
            raise ValueError(f"removed_hint_mode must be 'neutral' or 'random', got {removed_hint_mode!r}")

        if num_hints is not None:
            # Compact layout
            if max_hint_degree is None:
                max_hint_degree = num_hints
            elif max_hint_degree != num_hints:
                raise ValueError(
                    f"In compact layout, max_hint_degree must equal num_hints "
                    f"(got max_hint_degree={max_hint_degree}, num_hints={num_hints})"
                )
            n_vars = d + (1 if include_separator else 0) + num_hints
            self._compact_layout = True
        else:
            # Legacy layout: n_vars = 2d, separator at d, hint slots d+1..2d-1
            if not include_separator:
                raise ValueError("include_separator=False requires num_hints to be set (compact layout)")
            n_vars = 2 * d
            if max_hint_degree is None:
                max_hint_degree = d - 1
            num_hints = d - 1  # number of hint *slots* in legacy layout
            self._compact_layout = False

        super().__init__(n_vars, domain, name=f"{name}_d{d}_stage{curriculum_stage}", device=device)

        self.d = d
        self.curriculum_stage = curriculum_stage
        self.max_hint_degree = max_hint_degree
        self.num_hints = num_hints
        self.include_separator = include_separator
        self.removed_hint_mode = removed_hint_mode
        self.hint_start = d + (1 if include_separator else 0)

        max_stage = self.max_hint_degree
        if curriculum_stage < 0 or curriculum_stage > max_stage:
            raise ValueError(f"curriculum_stage must be between 0 and {max_stage}, got {curriculum_stage}")

    def _neutral_value(self):
        """Return the in-domain neutral value for removed hints."""
        return 1.0 if self.domain == "bipolar" else 0.0

    def _random_domain_values(self, shape):
        """Sample iid uniform domain values with the given shape."""
        if self.domain == "bipolar":
            return torch.randint(0, 2, shape, device=self.device).float() * 2 - 1
        return torch.randint(0, 2, shape, device=self.device).float()

    def sample(self, n_samples: int) -> torch.Tensor:
        neutral = self._neutral_value()
        samples = torch.full((n_samples, self.n_vars), neutral, device=self.device)

        # Sample x_1,...,x_d uniformly
        samples[:, :self.d] = self._random_domain_values((n_samples, self.d))

        # Separator at position d (if present) stays neutral.

        # Number of hints active at this stage (right-to-left removal):
        #   stage 0          → all max_hint_degree hints active
        #   stage k          → top k hints removed
        #   stage max_hint_degree → no hints active
        num_active = self.max_hint_degree - self.curriculum_stage

        # Hint slots: positions hint_start + (i-1) for i=1..num_hints.
        # Active iff i <= num_active.
        for i in range(1, self.num_hints + 1):
            pos = self.hint_start + (i - 1)
            if i <= num_active:
                # Active hint: prefix product/XOR of x_1..x_i
                if self.domain == "bipolar":
                    product = torch.ones(n_samples, device=self.device)
                    for j in range(i):
                        product *= samples[:, j]
                    samples[:, pos] = product
                else:
                    xor_val = torch.zeros(n_samples, device=self.device)
                    for j in range(i):
                        xor_val = (xor_val + samples[:, j]) % 2
                    samples[:, pos] = xor_val
            else:
                # Removed hint
                if self.removed_hint_mode == "random":
                    samples[:, pos] = self._random_domain_values((n_samples,))
                # else: stays neutral (already initialized)

        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        if self.removed_hint_mode != "neutral":
            raise NotImplementedError(
                "log_prob is only defined for removed_hint_mode='neutral' "
                "(random mode has continuous support over hint slots)"
            )
        batch_size = x.shape[0]
        log_probs = torch.full((batch_size,), float('-inf'), device=self.device)
        neutral = self._neutral_value()
        num_active = self.max_hint_degree - self.curriculum_stage

        for i in range(batch_size):
            sample = x[i]
            is_valid = True

            # Check data variables are in domain
            for j in range(self.d):
                if self.domain == "bipolar":
                    if abs(abs(sample[j].item()) - 1) > 1e-6:
                        is_valid = False
                        break
                else:
                    if sample[j].item() not in (0.0, 1.0):
                        is_valid = False
                        break

            if not is_valid:
                continue

            # Check separator (if present)
            if self.include_separator:
                if abs(sample[self.d].item() - neutral) > 1e-6:
                    continue

            # Check hint slots
            for k in range(1, self.num_hints + 1):
                pos = self.hint_start + (k - 1)
                if k > num_active:
                    expected = neutral
                else:
                    if self.domain == "bipolar":
                        expected = 1.0
                        for j in range(k):
                            expected *= sample[j].item()
                    else:
                        expected = 0.0
                        for j in range(k):
                            expected = (expected + sample[j].item()) % 2

                if abs(sample[pos].item() - expected) > 1e-6:
                    is_valid = False
                    break

            if is_valid:
                log_probs[i] = -self.d * np.log(2)

        return log_probs

    def all_points(self) -> torch.Tensor:
        if self.removed_hint_mode != "neutral":
            raise NotImplementedError(
                "all_points is only defined for removed_hint_mode='neutral'"
            )
        if self.domain == "bipolar":
            base_values = [-1, 1]
        else:
            base_values = [0, 1]

        base_combinations = list(itertools.product(base_values, repeat=self.d))
        n_points = len(base_combinations)
        neutral = self._neutral_value()
        num_active = self.max_hint_degree - self.curriculum_stage

        all_samples = torch.full((n_points, self.n_vars), neutral, device=self.device)

        for i, base_combo in enumerate(base_combinations):
            all_samples[i, :self.d] = torch.tensor(base_combo, dtype=torch.float32, device=self.device)

            # Separator (if present) stays neutral

            # Hint slots
            for k in range(1, self.num_hints + 1):
                if k <= num_active:
                    pos = self.hint_start + (k - 1)
                    if self.domain == "bipolar":
                        product = 1.0
                        for j in range(k):
                            product *= all_samples[i, j].item()
                        all_samples[i, pos] = product
                    else:
                        xor_val = 0.0
                        for j in range(k):
                            xor_val = (xor_val + all_samples[i, j].item()) % 2
                        all_samples[i, pos] = xor_val
                # else: stays neutral

        return all_samples


class ParityDTHintedDistribution(BaseBooleanDistribution):
    """Hinted distribution for ParityDecisionTree curriculum.

    Layout (no separator):
        n_vars = d + num_hints
        positions 0..d-1                 = data variables x_1..x_d (uniform bipolar)
        positions d..d+num_hints-1       = hint slots

    Hint structure (only the L *internal* layers are hinted; output leaves
    are NOT). Each branching node at layer l with parity tuple
    `branching_parities[l-1][n] = (i_1, i_2, ..., i_k)` contributes k
    hint slots holding the values x_{i_1}..x_{i_k}.

    Total num_hints = (2^L - 1) * k.

    Flat ordering of hints (small-l first, left-to-right within layer,
    var-position-in-tuple last):
        for l in 1..L:
            for node n in 0..2^{l-1}-1:
                for var v in 0..k-1:
                    one slot per (l, n, v)

    Two stage granularities:

      "per_layer_half" (2L+1 stages):
        Removal walks the layers from largest l down to 1, at each layer
        first removing var=k-1, then k-2, ..., 0 across ALL nodes in that
        layer simultaneously. With k=2 this is "remove second var of last
        layer, then first var of last layer, then second of layer L-1, ...".
        Final stage (k*L) = no hints.

      "per_bit" (num_hints+1 stages):
        Right-to-left in the flat order. Stage k removes the last k
        positions in the flat order; stage 0 = all on; stage num_hints =
        none on.

    Two fill modes for removed slots ('removed_hint_mode'):
        "neutral" : +1 (bipolar) — only bipolar is supported here.
        "random"  : iid uniform bipolar.
    """

    def __init__(self, tree: 'ParityDecisionTree', d: int,
                 curriculum_stage: int = 0,
                 granularity: str = "per_layer_half",
                 removed_hint_mode: str = "neutral",
                 domain: str = "bipolar",
                 name: str = "ParityDTHinted",
                 device: torch.device = None):
        if domain != "bipolar":
            raise ValueError("ParityDTHintedDistribution only supports bipolar")
        if granularity not in ("per_layer_half", "per_bit"):
            raise ValueError(f"granularity must be 'per_layer_half' or 'per_bit', got {granularity!r}")
        if removed_hint_mode not in ("neutral", "random"):
            raise ValueError(f"removed_hint_mode must be 'neutral' or 'random', got {removed_hint_mode!r}")

        self.tree = tree
        self.d = d
        self.L = tree.L
        self.k = tree.k
        self.granularity = granularity
        self.removed_hint_mode = removed_hint_mode

        # Flat (layer, node, var) order — small-l first.
        self.hint_positions: List[Tuple[int, int, int]] = []
        # Also store the data-variable index each hint slot mirrors.
        self.hint_data_indices: List[int] = []
        for l in range(1, self.L + 1):
            layer_parities = tree.branching_parities[l - 1]
            for n, parity in enumerate(layer_parities):
                for v in range(self.k):
                    self.hint_positions.append((l, n, v))
                    self.hint_data_indices.append(parity[v])

        self.num_hints = len(self.hint_positions)
        n_vars = d + self.num_hints

        super().__init__(n_vars, domain,
                         name=f"{name}_d{d}_L{self.L}_k{self.k}_{granularity}_{removed_hint_mode}_stage{curriculum_stage}",
                         device=device)

        # Determine total stages for chosen granularity.
        if granularity == "per_layer_half":
            self.num_stages = self.k * self.L + 1
        else:
            self.num_stages = self.num_hints + 1
        if curriculum_stage < 0 or curriculum_stage >= self.num_stages:
            raise ValueError(
                f"curriculum_stage must be 0..{self.num_stages - 1}, got {curriculum_stage}")
        self.curriculum_stage = curriculum_stage

        self.active_mask: List[bool] = self._compute_active_mask()

    def _compute_active_mask(self) -> List[bool]:
        mask = [True] * self.num_hints
        if self.granularity == "per_bit":
            # Stage k removes the last k items in flat order.
            removed_count = self.curriculum_stage
            for i in range(self.num_hints):
                if i >= self.num_hints - removed_count:
                    mask[i] = False
            return mask

        # per_layer_half: stage k removes the first k "layer-var" units in the
        # right-to-left order (layer L var k-1, layer L var k-2, ..., layer 1 var 0).
        # Build the ordered list of (layer, var) units.
        layer_var_units = []
        for l in range(self.L, 0, -1):
            for v in range(self.k - 1, -1, -1):
                layer_var_units.append((l, v))
        # First `curriculum_stage` of these units are removed.
        removed_units = set(layer_var_units[:self.curriculum_stage])
        for i, (l, _n, v) in enumerate(self.hint_positions):
            if (l, v) in removed_units:
                mask[i] = False
        return mask

    def _random_domain_values(self, shape):
        return torch.randint(0, 2, shape, device=self.device).float() * 2 - 1

    def sample(self, n_samples: int) -> torch.Tensor:
        # Bipolar neutral = +1; we initialize hint slots to +1 by default.
        samples = torch.ones((n_samples, self.n_vars), device=self.device)

        # Sample x_1..x_d uniform bipolar.
        samples[:, :self.d] = self._random_domain_values((n_samples, self.d))

        # Fill hint slots.
        hint_start = self.d
        for i, (active, data_idx) in enumerate(zip(self.active_mask, self.hint_data_indices)):
            pos = hint_start + i
            if active:
                samples[:, pos] = samples[:, data_idx]
            else:
                if self.removed_hint_mode == "random":
                    samples[:, pos] = self._random_domain_values((n_samples,))
                # else: stays +1 (neutral)
        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        # Uniform on data ⇒ -d·log(2) for any valid sample.
        # (We don't validate the hint slots here; sample-mode evaluation
        # never calls this.)
        batch_size = x.shape[0]
        return torch.full((batch_size,), -self.d * np.log(2), device=self.device)


class AlternatingCircuitHintedDistribution(BaseBooleanDistribution):
    """Hinted distribution for RandomAlternatingCircuit curriculum.

    Layout (n_vars = d + 1 + num_hints where num_hints = circuit.get_hint_count()):
        positions 0..d-1          = data variables (uniform Boolean)
        position  d               = separator (neutral value)
        positions d+1..d+num_hints = hints: values of all internal nodes
                                    except the output, ordered by layer
                                    (layer 1, then layer 2, ..., then layer L-1)

    Curriculum stages 0..L-1:
        stage 0   : all hints active (easiest)
        stage k   : hints from top `remove_layers` layers removed
                    (remove_layers = stage by default; skip_k variant
                    uses remove_layers = k * stage, clamped to L-1)
        stage L-1 : all hints removed (hardest)

    Removed hints are set to +1 (bipolar) or 0 (binary).
    """

    def __init__(self, circuit: 'RandomAlternatingCircuit',
                 curriculum_stage: int = 0, domain: str = "bipolar",
                 name: str = "AltCircuitHinted", device: torch.device = None,
                 skip_k: int = 1, num_stages: Optional[int] = None):
        num_hints = circuit.get_hint_count()
        n_vars = circuit.d + 1 + num_hints
        super().__init__(n_vars, domain,
                         name=f"{name}_d{circuit.d}_stage{curriculum_stage}",
                         device=device)
        self.circuit = circuit
        self.curriculum_stage = curriculum_stage
        self.skip_k = skip_k
        self.d = circuit.d
        self.L = circuit.L

        # Determine the number of stages (skip_k shrinks it).
        if num_stages is None:
            num_stages = (self.L + skip_k - 1) // skip_k  # ceil(L / skip_k)
        self.num_stages = num_stages

        if curriculum_stage < 0 or curriculum_stage > num_stages - 1:
            raise ValueError(
                f"curriculum_stage must be 0..{num_stages - 1}, got {curriculum_stage}")

        # Build the ordered list of hint positions: (layer, node_idx).
        # Layer 1 first, then layer 2, ..., then layer L-1.
        # (The output at layer L is NOT a hint.)
        self.hint_positions: List[Tuple[int, int]] = []
        for l in range(1, self.L):  # layers 1..L-1
            num_nodes = circuit.get_layer_size(l)
            for idx in range(num_nodes):
                self.hint_positions.append((l, idx))

        # Stage k removes top (skip_k * k) layers. At the last stage,
        # clamp to L-1 so at least hints from layer 1 can be off too.
        remove_layers = min(skip_k * curriculum_stage, self.L - 1)
        # Active mask: True = hint is shown, False = removed.
        self.active_mask: List[bool] = []
        for (l, _idx) in self.hint_positions:
            removed = (l >= self.L - remove_layers) if remove_layers > 0 else False
            # Special case: at final stage remove everything.
            if curriculum_stage >= num_stages - 1:
                removed = True
            self.active_mask.append(not removed)

    def _neutral_value(self):
        return 1.0 if self.domain == "bipolar" else 0.0

    def sample(self, n_samples: int) -> torch.Tensor:
        neutral = self._neutral_value()
        samples = torch.full((n_samples, self.n_vars), neutral,
                             device=self.device)

        # Sample data variables uniformly
        if self.domain == "bipolar":
            samples[:, :self.d] = (
                torch.randint(0, 2, (n_samples, self.d),
                              device=self.device).float() * 2 - 1
            )
        else:
            samples[:, :self.d] = (
                torch.randint(0, 2, (n_samples, self.d),
                              device=self.device).float()
            )

        # Position d = separator (already neutral)

        # Compute all internal node values from the data.
        # evaluate_all_nodes needs full (batch, n_vars) input; it reads
        # only the first d columns.
        node_values = self.circuit.evaluate_all_nodes(samples)

        # Fill active hints
        hint_start = self.d + 1
        for i, ((layer, node_idx), active) in enumerate(
                zip(self.hint_positions, self.active_mask)):
            if active:
                samples[:, hint_start + i] = node_values[(layer, node_idx)]
            # else: stays neutral

        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        # Uniform on data => log_prob = -d * log(2)  for valid samples.
        return torch.full((batch_size,), -self.d * np.log(2),
                          device=self.device)


class TeacherActivationHintedDistribution(BaseBooleanDistribution):
    """Hinted distribution for RandomReLUTeacher CoT-style curriculum.

    Layout (n_vars = d + 1 + L * width):
        positions 0..d-1            = data variables (uniform bipolar)
        position  d                 = separator (neutral value = +1)
        positions d+1..d+L*width    = teacher hidden activations,
                                      layer 1 first then layer 2 etc.

    Curriculum stages 0..num_stages-1:
        stage 0                     : all L layers hinted (easiest)
        stage k (skip_k=1)          : top k layers removed
        final stage                 : no hints (direct learning)

    With skip_k > 1: stage k removes top (skip_k * k) layers, giving
    ceil((L+1) / skip_k) stages (the +1 makes room for the final
    "no hints" stage).

    Removed hints are filled with 0 (the "neutral" post-ReLU value).
    """

    def __init__(self, teacher: 'RandomReLUTeacher',
                 curriculum_stage: int = 0, domain: str = "bipolar",
                 name: str = "TeacherHinted", device: torch.device = None,
                 skip_k: int = 1, num_stages: Optional[int] = None):
        self.teacher = teacher
        self.d = teacher.d
        self.L = teacher.depth
        self.width = teacher.width
        num_hints = self.L * self.width
        n_vars = self.d + 1 + num_hints
        super().__init__(n_vars, domain,
                         name=f"{name}_d{self.d}_L{self.L}_stage{curriculum_stage}",
                         device=device)
        self.curriculum_stage = curriculum_stage
        self.skip_k = skip_k

        # Default num_stages: ceil((L + 1) / skip_k), where the +1 is the
        # direct (no-hint) stage at the end.
        if num_stages is None:
            num_stages = (self.L + 1 + skip_k - 1) // skip_k
        self.num_stages = num_stages

        if curriculum_stage < 0 or curriculum_stage > num_stages - 1:
            raise ValueError(
                f"curriculum_stage must be 0..{num_stages - 1}, got {curriculum_stage}")

        # Determine which layers are hinted at this stage.
        # Stage 0 -> 0 layers removed (all hints active).
        # Stage k -> min(skip_k * k, L) layers removed (from the top).
        remove_layers = min(skip_k * curriculum_stage, self.L)
        # Layer-level active mask.
        self.layer_active: List[bool] = []
        for l in range(1, self.L + 1):
            removed = (l > self.L - remove_layers) if remove_layers > 0 else False
            self.layer_active.append(not removed)

    def _neutral_value(self):
        # Post-ReLU activations are non-negative, so 0 is the natural
        # "absent hint" value.
        return 0.0

    def sample(self, n_samples: int) -> torch.Tensor:
        samples = torch.zeros((n_samples, self.n_vars), device=self.device)

        # Sample data variables uniformly in bipolar.
        samples[:, :self.d] = (
            torch.randint(0, 2, (n_samples, self.d),
                          device=self.device).float() * 2 - 1
        )
        # Separator at position d: set to +1 so it's distinct from the
        # "zero" used for removed hints.
        samples[:, self.d] = 1.0

        # Evaluate teacher activations. The teacher reads only the first
        # d columns.
        activations = self.teacher.evaluate_layers(samples)
        # activations[l-1] has shape (n_samples, width); corresponds to
        # layer l (1-indexed).

        hint_start = self.d + 1
        for i, active in enumerate(self.layer_active):
            layer_slice = slice(hint_start + i * self.width,
                                hint_start + (i + 1) * self.width)
            if active:
                samples[:, layer_slice] = activations[i]
            # else: stays 0 (neutral)

        return samples

    def log_prob(self, x: torch.Tensor) -> torch.Tensor:
        batch_size = x.shape[0]
        return torch.full((batch_size,), -self.d * np.log(2),
                          device=self.device)


class FeedforwardNN(nn.Module):
    """Feedforward neural network for Boolean function learning."""

    def __init__(self, n_input: int, depth: int, width: int, domain: str = "bipolar"):
        super().__init__()
        self.domain = domain

        layers = []

        # Input layer
        layers.append(nn.Linear(n_input, width))
        layers.append(nn.ReLU())
        
        # Hidden layers
        for _ in range(depth - 1):
            layers.append(nn.Linear(width, width))
            layers.append(nn.ReLU())
            
        # Output layer
        layers.append(nn.Linear(width, 1))
        
        self.network = nn.Sequential(*layers)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        output = self.network(x).squeeze(-1)
        return output  # Raw linear output, no final activation


class SphericalHarmonics:
    """Handle spherical harmonics basis for Boolean functions."""
    
    def __init__(self, n_vars: int, domain: str = "bipolar", device: torch.device = None):
        self.n_vars = n_vars
        self.domain = domain
        self.device = device or torch.device('cpu')
        
    def fourier_basis(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute Fourier basis functions for the Boolean domain.
        
        For bipolar domain {-1,1}^n, Fourier functions are products of coordinates.
        For binary domain {0,1}^n, we use (-1)^(x_i) for each coordinate.
        """
        n_samples, n_vars = x.shape
        n_basis = 2 ** n_vars
        
        # Generate all possible subsets of variables
        basis_values = torch.ones(n_samples, n_basis, device=x.device, dtype=x.dtype)
        
        for i in range(n_basis):
            # Convert i to binary representation
            binary = [(i >> j) & 1 for j in range(n_vars)]
            
            for j, bit in enumerate(binary):
                if bit == 1:
                    if self.domain == "bipolar":
                        basis_values[:, i] *= x[:, j]
                    else:
                        # For binary domain, use (-1)^(x_j) 
                        basis_values[:, i] *= (-1) ** x[:, j]
                        
        return basis_values
    
    def fourier_basis_subset(self, x: torch.Tensor, max_basis_functions: int) -> torch.Tensor:
        """
        Compute a subset of Fourier basis functions for the Boolean domain to avoid memory issues.

        Args:
            x: Input tensor of shape (n_samples, n_vars)
            max_basis_functions: Maximum number of basis functions to compute

        Returns:
            Tensor of shape (n_samples, max_basis_functions) with basis function values
        """
        n_samples, n_vars = x.shape
        n_basis = min(max_basis_functions, 2 ** n_vars)

        # Generate the subset of basis functions
        basis_values = torch.ones(n_samples, n_basis, device=x.device, dtype=x.dtype)

        for i in range(n_basis):
            # Convert i to binary representation
            binary = [(i >> j) & 1 for j in range(n_vars)]

            for j, bit in enumerate(binary):
                if bit == 1:
                    if self.domain == "bipolar":
                        basis_values[:, i] *= x[:, j]
                    else:
                        # For binary domain, use (-1)^(x_j)
                        basis_values[:, i] *= (-1) ** x[:, j]

        return basis_values

    def fourier_basis_targeted(self, x: torch.Tensor, target_indices: List[int]) -> torch.Tensor:
        """
        Compute specific Fourier basis functions by their indices.

        This is efficient for computing a small number of specific basis functions
        even when their indices are very large (e.g., full parity at index 2^d - 1).

        Args:
            x: Input tensor of shape (n_samples, n_vars)
            target_indices: List of basis function indices to compute

        Returns:
            Tensor of shape (n_samples, len(target_indices)) with basis function values
        """
        n_samples, n_vars = x.shape
        n_target = len(target_indices)

        basis_values = torch.ones(n_samples, n_target, device=x.device, dtype=x.dtype)

        for k, idx in enumerate(target_indices):
            for j in range(n_vars):
                if (idx >> j) & 1:
                    if self.domain == "bipolar":
                        basis_values[:, k] *= x[:, j]
                    else:
                        basis_values[:, k] *= (-1) ** x[:, j]

        return basis_values
    
    def project_function(self, func: BooleanFunction,
                        distribution: BaseBooleanDistribution,
                        num_samples: Optional[int] = None,
                        max_fourier_basis: int = 1024,
                        target_indices: Optional[List[int]] = None) -> torch.Tensor:
        """Project function onto Walsh basis with respect to given distribution.

        Args:
            func: Boolean function to project
            distribution: Distribution to project with respect to
            num_samples: If provided, sample this many points instead of using all points
            max_fourier_basis: Max sequential basis functions (legacy mode)
            target_indices: If provided, compute only these specific basis function indices
        """

        # Get points - either all points or sampled points
        if num_samples is None:
            points = distribution.all_points()
        else:
            points = distribution.sample(num_samples)

        # Evaluate function
        func_values = func(points)

        # Compute Fourier basis
        if target_indices is not None:
            # Targeted mode: compute only specific basis functions
            fourier_values = self.fourier_basis_targeted(points, target_indices)
        elif num_samples is not None and self.n_vars > 16:
            # Legacy: sequential subset for large n_vars with sampling
            max_basis_functions = min(max_fourier_basis, 2 ** self.n_vars)
            fourier_values = self.fourier_basis_subset(points, max_basis_functions)
        else:
            # Full computation for small n_vars or exact computation
            fourier_values = self.fourier_basis(points)

        # Compute projections (expectations)
        if isinstance(distribution, UniformBooleanDistribution) or num_samples is not None:
            # For uniform distribution or when sampling, just average
            projections = torch.mean(func_values.unsqueeze(1) * fourier_values, dim=0)
        else:
            # For other distributions with exact computation, weight by probabilities
            log_probs = distribution.log_prob(points)
            probs = torch.exp(log_probs)
            weighted_values = func_values.unsqueeze(1) * fourier_values * probs.unsqueeze(1)
            projections = torch.sum(weighted_values, dim=0)

        return projections


class BooleanFunctionLearner:
    """Main class for learning Boolean functions with neural networks."""
    
    def __init__(self, target_function: BooleanFunction, 
                 loss_distribution: BaseBooleanDistribution,
                 sample_distribution: Optional[BaseBooleanDistribution] = None,
                 curriculum_distributions: Optional[List[BaseBooleanDistribution]] = None,
                 network_depth: int = 2,
                 network_width: int = 10,
                 learning_rate: float = 0.01,
                 batch_size: int = 1,
                 loss_fn: str = "mse",
                 lr_scheduler_step_size: Optional[int] = None, 
                 lr_scheduler_gamma: Optional[float] = None,
                 compute_accuracy: bool = True,
                 max_fourier_basis: int = 1024,
                 projection_basis_functions: Optional[List[str]] = None,
                 projection_distribution_mode: str = "loss",
                 hinted_projection_basis_functions: Optional[List[str]] = None,
                 track_first_layer: bool = False,
                 curriculum_target_functions: Optional[List[Any]] = None,
                 compute_projections: bool = True,
                 projection_sample_size: int = 10000):

        self.target_function = target_function
        self.loss_distribution = loss_distribution
        self.sample_distribution = sample_distribution or loss_distribution
        self.curriculum_distributions = curriculum_distributions  # List of distributions for curriculum learning
        # List of target functions for "target shift" curriculum: at stage k the
        # network is trained against curriculum_target_functions[k] but always
        # *evaluated* against the constant final self.target_function. The input
        # distribution does NOT change between stages in this mode.
        self.curriculum_target_functions = curriculum_target_functions
        self.compute_accuracy = compute_accuracy  # Flag to choose between accuracy and error computation
        self.max_fourier_basis = max_fourier_basis  # Maximum number of Fourier basis functions to compute
        self.projection_basis_functions = projection_basis_functions  # Specific basis functions to track
        # "loss"   : projections sampled from self.loss_distribution (default, legacy).
        # "hinted" : during curriculum training, projections sampled from the *current
        #            curriculum stage* distribution (i.e. the same distribution the
        #            network is currently being trained on). Outside curriculum
        #            training this falls back to "loss".
        if projection_distribution_mode not in ("loss", "hinted"):
            raise ValueError(f"projection_distribution_mode must be 'loss' or 'hinted', got {projection_distribution_mode!r}")
        self.projection_distribution_mode = projection_distribution_mode
        self.track_first_layer = track_first_layer
        self.compute_projections = compute_projections
        self.projection_sample_size = projection_sample_size
        
        # Device detection and setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name(0)}")
        
        # Set device on distributions
        self.loss_distribution.device = self.device
        self.sample_distribution.device = self.device
        if self.curriculum_distributions:
            for dist in self.curriculum_distributions:
                dist.device = self.device
        
        # Initialize network
        self.network = FeedforwardNN(
            target_function.n_vars, network_depth, network_width, target_function.domain
        ).to(self.device)
        
        # Setup optimizer
        self.optimizer = optim.SGD(self.network.parameters(), lr=learning_rate)
        
        if lr_scheduler_step_size and lr_scheduler_gamma:
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=lr_scheduler_step_size, gamma=lr_scheduler_gamma)
        else:
            self.scheduler = None
            
        self.batch_size = batch_size
        
        # Setup loss function
        if loss_fn == "mse":
            self.loss_fn = nn.MSELoss()
        else:
            raise ValueError(f"Unknown loss function: {loss_fn}")
            
        # Track training history
        self.loss_history = []
        self.step_count = 0

        # Create a SphericalHarmonics instance for projection calculations
        self.harmonics = SphericalHarmonics(target_function.n_vars, target_function.domain, device=self.device)

        # Pre-compute targeted projection indices if specific basis functions are given
        if self.projection_basis_functions:
            self.projection_labels, self.projection_indices = get_basis_function_info(
                target_function.n_vars, self.projection_basis_functions
            )
        else:
            self.projection_labels = None
            self.projection_indices = None

        # Separate set of projections that are *always* computed under the
        # current curriculum stage distribution (hinted), regardless of the
        # global projection_distribution_mode. Useful when the main projections
        # are unhinted (clean) but you still want to track e.g. the target
        # parity coefficient under the hinted distribution.
        self.hinted_projection_basis_functions = hinted_projection_basis_functions
        if self.hinted_projection_basis_functions:
            self.hinted_projection_labels, self.hinted_projection_indices = get_basis_function_info(
                target_function.n_vars, self.hinted_projection_basis_functions
            )
        else:
            self.hinted_projection_labels = None
            self.hinted_projection_indices = None
        
    def save_checkpoint(self, path: str, results: Dict[str, Any], step: int,
                        max_steps: int, curriculum_stage: int = None,
                        stage_length: int = None):
        """Save training checkpoint to disk.

        Args:
            path: File path for the checkpoint (.pt file)
            results: Accumulated results dictionary from training
            step: Current training step
            max_steps: Total training steps
            curriculum_stage: Current curriculum stage (if using curriculum)
            stage_length: Steps per curriculum stage (if using curriculum)
        """
        # Convert projection_history tensors to CPU for serialization
        results_to_save = dict(results)
        if 'projection_history' in results_to_save:
            results_to_save['projection_history'] = [
                p.cpu() if isinstance(p, torch.Tensor) else p
                for p in results_to_save['projection_history']
            ]
        if 'hinted_projection_history' in results_to_save:
            results_to_save['hinted_projection_history'] = [
                p.cpu() if isinstance(p, torch.Tensor) else p
                for p in results_to_save['hinted_projection_history']
            ]

        checkpoint = {
            'network_state_dict': self.network.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'step': step,
            'max_steps': max_steps,
            'step_count': self.step_count,
            'loss_history': self.loss_history,
            'results': results_to_save,
            'curriculum_stage': curriculum_stage,
            'stage_length': stage_length,
            'torch_rng_state': torch.get_rng_state(),
            'numpy_rng_state': np.random.get_state(),
        }
        if torch.cuda.is_available():
            checkpoint['cuda_rng_state'] = torch.cuda.get_rng_state()

        # Write to temp file then rename for atomicity
        tmp_path = path + '.tmp'
        torch.save(checkpoint, tmp_path)
        os.replace(tmp_path, path)
        print(f"Checkpoint saved at step {step} -> {path}")

    def load_checkpoint(self, path: str) -> Dict[str, Any]:
        """Load training checkpoint from disk.

        Args:
            path: Path to checkpoint file

        Returns:
            Dictionary with: results, resume_step, max_steps, curriculum_stage, stage_length
        """
        checkpoint = torch.load(path, map_location=self.device, weights_only=False)

        self.network.load_state_dict(checkpoint['network_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        if self.scheduler and checkpoint['scheduler_state_dict'] is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.step_count = checkpoint['step_count']
        self.loss_history = checkpoint['loss_history']

        # Restore RNG states (must be on CPU for torch.set_rng_state)
        torch.set_rng_state(checkpoint['torch_rng_state'].cpu())
        np.random.set_state(checkpoint['numpy_rng_state'])
        if torch.cuda.is_available() and 'cuda_rng_state' in checkpoint:
            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'].cpu())

        # Move projection tensors back to device
        results = checkpoint['results']
        if 'projection_history' in results:
            results['projection_history'] = [
                p.to(self.device) if isinstance(p, torch.Tensor) else p
                for p in results['projection_history']
            ]
        if 'hinted_projection_history' in results:
            results['hinted_projection_history'] = [
                p.to(self.device) if isinstance(p, torch.Tensor) else p
                for p in results['hinted_projection_history']
            ]
        else:
            # Backwards compat: older checkpoints don't have this key
            results['hinted_projection_history'] = []

        print(f"Checkpoint loaded from {path} (step {checkpoint['step']}/{checkpoint['max_steps']})")

        return {
            'results': results,
            'resume_step': checkpoint['step'],
            'max_steps': checkpoint['max_steps'],
            'curriculum_stage': checkpoint.get('curriculum_stage'),
            'stage_length': checkpoint.get('stage_length'),
        }

    def compute_loss_on_distribution(self, distribution: BaseBooleanDistribution, num_samples: Optional[int] = None) -> tuple[float, float]:
        """
        Compute/estimate loss and accuracy/error with respect to a specific distribution.
        If num_samples is provided, it estimates using that many samples.
        Otherwise, it computes exactly over all points if n_vars is small.
        
        Returns:
            Tuple of (loss, metric) where metric is either:
            - accuracy (0-1) if self.compute_accuracy=True (Code_juntas style)
            - error (0-1) if self.compute_accuracy=False (1 - accuracy)
        """
        if num_samples is None:
            if self.target_function.n_vars > 16:
                raise ValueError(f"n_vars ({self.target_function.n_vars}) is too large for exact loss computation. "
                                 "Please provide num_samples.")
            points = distribution.all_points()
        else:
            points = distribution.sample(num_samples)

        with torch.no_grad():
            self.network.eval()  # Set model to evaluation mode
            predictions = self.network(points)
            targets = self.target_function(points)
            loss = self.loss_fn(predictions, targets)
            
            # Compute domain-appropriate accuracy
            if self.target_function.domain == "bipolar":
                # Round predictions to nearest integer and compare to targets
                # Works for {-1,+1} targets (standard parity) and also for
                # multi-valued targets like {-2,0,+2} (r-sparse functions)
                accuracy = (predictions.round() == targets).float().mean()
            else:
                # For binary domain {0,1}: use threshold-based accuracy
                binary_predictions = (predictions > 0.5).float()  # Convert to {0., 1.}
                accuracy = (binary_predictions == targets).float().mean()

            # Return accuracy or error based on flag
            metric = accuracy.item() if self.compute_accuracy else (1.0 - accuracy.item())

            self.network.train()  # Set model back to training mode

        return loss.item(), metric
    
    def train_step(self) -> tuple[float, float]:
        """Perform one training step.
        
        Returns:
            Tuple of (loss, metric) where metric is accuracy or error based on self.compute_accuracy
        """
        self.optimizer.zero_grad()
        
        # Sample from sample distribution
        x = self.sample_distribution.sample(self.batch_size)
        
        # Get predictions and targets
        predictions = self.network(x)
        targets = self.target_function(x)
        
        # Compute loss
        loss = self.loss_fn(predictions, targets)
        
        # Compute domain-appropriate training accuracy
        with torch.no_grad():
            if self.target_function.domain == "bipolar":
                # Round predictions to nearest integer and compare to targets
                # Works for {-1,+1} targets (standard parity) and also for
                # multi-valued targets like {-2,0,+2} (r-sparse functions)
                train_accuracy = (predictions.round() == targets).float().mean()
            else:
                # For binary domain {0,1}: use threshold-based accuracy
                binary_predictions = (predictions > 0.5).float()  # Convert to {0., 1.}
                train_accuracy = (binary_predictions == targets).float().mean()
            # Return accuracy or error based on flag
            metric = train_accuracy.item() if self.compute_accuracy else (1.0 - train_accuracy.item())
        
        # Backprop
        loss.backward()
        self.optimizer.step()
        
        if self.scheduler:
            self.scheduler.step()
        
        self.step_count += 1
        loss_value = loss.item()
        self.loss_history.append(loss_value)
        
        return loss_value, metric
    
    def train(self, max_steps: Optional[int] = None, max_epochs: Optional[int] = None,
              target_error: Optional[float] = None, test_every: int = 100,
              test_sample_size: int = 10000, computation_mode: str = 'sample',
              use_curriculum: bool = None,
              checkpoint_dir: Optional[str] = None, checkpoint_every: int = 5000,
              resume_checkpoint: Optional[str] = None,
              wall_deadline: Optional[float] = None) -> Dict[str, Any]:
        """
        Train the network.

        Args:
            max_steps: Maximum number of training steps (mutually exclusive with max_epochs)
            max_epochs: Maximum number of training epochs (mutually exclusive with max_steps)
            target_error: Stop when loss on loss_distribution reaches this value
            test_every: How often to evaluate loss on loss_distribution
            test_sample_size: Number of samples to use for testing and projection
            computation_mode: 'sample' for estimation, 'exact' for full computation.
            use_curriculum: If True, use curriculum_distributions for staged training.
                          If None, automatically use curriculum if available.
            checkpoint_dir: Directory to save periodic checkpoints (None = no checkpointing)
            checkpoint_every: Save checkpoint every N steps
            resume_checkpoint: Path to checkpoint file to resume from

        Returns:
            Dictionary with training results
        """
        # Validate input arguments
        if max_steps is not None and max_epochs is not None:
            raise ValueError("Cannot specify both max_steps and max_epochs")
        if max_steps is None and max_epochs is None:
            max_steps = 1000  # Default fallback
            
        # Determine curriculum usage
        # Two independent curriculum mechanisms:
        #   1. distribution-curriculum (curriculum_distributions): switch the
        #      *sample distribution* per stage. Target stays fixed.
        #   2. target-curriculum (curriculum_target_functions): switch the
        #      *target function* per stage. Distribution stays fixed.
        # Both can be active simultaneously, in which case both swap per stage.
        use_dist_curriculum = self.curriculum_distributions is not None and len(self.curriculum_distributions) > 0
        use_target_curriculum = self.curriculum_target_functions is not None and len(self.curriculum_target_functions) > 0
        if use_curriculum is None:
            use_curriculum = use_dist_curriculum or use_target_curriculum
        elif use_curriculum and not (use_dist_curriculum or use_target_curriculum):
            raise ValueError("use_curriculum=True but neither curriculum_distributions nor curriculum_target_functions provided")

        # Number of stages: if both curricula are set, lengths must match.
        if use_dist_curriculum and use_target_curriculum:
            if len(self.curriculum_distributions) != len(self.curriculum_target_functions):
                raise ValueError("curriculum_distributions and curriculum_target_functions must have equal length")

        if use_curriculum:
            n_dist = len(self.curriculum_distributions) if use_dist_curriculum else 0
            n_tgt = len(self.curriculum_target_functions) if use_target_curriculum else 0
            print(f"Using curriculum learning (distribution stages={n_dist}, target stages={n_tgt})")
            
        # Convert epochs to steps if needed
        if max_epochs is not None:
            if computation_mode == 'exact':
                # In exact mode, an epoch means seeing every point in the domain
                domain_size = 2 ** self.target_function.n_vars
                steps_per_epoch = max(1, domain_size // self.batch_size)
                print(f"Using exact mode: {steps_per_epoch} steps per epoch")
            else:
                # In sample mode, use a reasonable fixed number of steps per epoch
                # This should be enough steps to get good coverage of the function
                steps_per_epoch = max(100, min(1000, 2 ** min(self.target_function.n_vars, 10)))
                print(f"Using sample mode: {steps_per_epoch} steps per epoch")
            
            max_steps = max_epochs * steps_per_epoch
            print(f"Training for {max_epochs} epochs = {max_steps} steps")
            print(f"(Batch size: {self.batch_size}, Steps per epoch: {steps_per_epoch})")
            
            # Show domain size for context in sample mode
            if computation_mode == 'sample':
                domain_size = 2 ** self.target_function.n_vars
                print(f"(Domain size: {domain_size} - sampling randomly)")
        else:
            print(f"Training for {max_steps} steps")
        # Set up results dictionary with appropriate metric names
        metric_name = 'accuracies' if self.compute_accuracy else 'errors'
        results = {
            'loss_history': [],
            f'train_{metric_name}': [],
            'test_losses': [],
            f'test_{metric_name}': [],
            'hinted_test_losses': [],
            f'hinted_test_{metric_name}': [],
            'test_steps': [],
            'projection_history': [],
            'hinted_projection_history': [],
            'projection_distribution_mode': self.projection_distribution_mode,
            'final_step': 0,
            'compute_accuracy': self.compute_accuracy,  # Store flag in results for reference
            'curriculum_info': {
                'used_curriculum': use_curriculum,
                'used_dist_curriculum': use_dist_curriculum,
                'used_target_curriculum': use_target_curriculum,
                'num_stages': (len(self.curriculum_distributions) if use_dist_curriculum
                               else (len(self.curriculum_target_functions) if use_target_curriculum else 0)),
                'stage_history': []  # Will track which stage was used at each step
            }
        }
        # First-layer weight snapshots: one tensor per test step (CPU, detached)
        if self.track_first_layer:
            results['first_layer_weight_history'] = []
            results['first_layer_bias_history'] = []
            results['first_layer_steps'] = []

        # --- Checkpoint resume logic ---
        start_step = 0
        resumed_curriculum_stage = None
        resumed_stage_length = None

        if resume_checkpoint and os.path.exists(resume_checkpoint):
            ckpt_info = self.load_checkpoint(resume_checkpoint)
            results = ckpt_info['results']
            start_step = ckpt_info['resume_step'] + 1  # resume from next step
            if ckpt_info['max_steps'] is not None:
                max_steps = ckpt_info['max_steps']
            resumed_curriculum_stage = ckpt_info.get('curriculum_stage')
            resumed_stage_length = ckpt_info.get('stage_length')
            print(f"Resuming training from step {start_step}/{max_steps}")

        # --- SIGUSR1 handler for graceful preemption ---
        self._checkpoint_and_exit = False
        _checkpoint_path = None
        if checkpoint_dir:
            os.makedirs(checkpoint_dir, exist_ok=True)
            _checkpoint_path = os.path.join(checkpoint_dir, 'training_checkpoint.pt')

        def _sigusr1_handler(signum, frame):
            print(f"\nReceived SIGUSR1 — will checkpoint and exit after current step.")
            self._checkpoint_and_exit = True

        old_handler = signal.signal(signal.SIGUSR1, _sigusr1_handler)

        try:
            pbar = tqdm(range(start_step, max_steps), desc="Training",
                        initial=start_step, total=max_steps,
                        mininterval=30.0, maxinterval=120.0)

            # Determine if we can do exact computations
            if computation_mode == 'exact' and self.target_function.n_vars > 16:
                warnings.warn(f"Exact computation mode is not recommended for n_vars > 16 "
                              f"(currently {self.target_function.n_vars}). "
                              f"This may be very slow or run out of memory.")

            compute_exact = computation_mode == 'exact'
            calculate_projections = self.compute_projections
            use_exact_projections = self.target_function.n_vars <= 16
            use_targeted_projections = self.projection_indices is not None

            # Pre-generate points for testing/projection
            points_for_eval = None
            fourier_values = None
            projection_sample_size = self.projection_sample_size

            if calculate_projections:
                if use_targeted_projections:
                    # Targeted mode: compute only specific basis functions
                    if use_exact_projections:
                        points_for_eval = self.loss_distribution.all_points()
                        fourier_values = self.harmonics.fourier_basis_targeted(
                            points_for_eval, self.projection_indices)
                    # else: will sample during training
                elif use_exact_projections:
                    # Legacy mode: compute all basis functions for small n_vars
                    points_for_eval = self.loss_distribution.all_points()
                    fourier_values = self.harmonics.fourier_basis(points_for_eval)
                # else: will sample during training

            # Initialize curriculum tracking
            if use_curriculum:
                if use_dist_curriculum:
                    num_stages = len(self.curriculum_distributions)
                else:
                    num_stages = len(self.curriculum_target_functions)
                stage_length = resumed_stage_length if resumed_stage_length else max_steps // num_stages
                current_stage = resumed_curriculum_stage if resumed_curriculum_stage is not None else 0
                if start_step == 0:
                    print(f"Curriculum: {num_stages} stages, {stage_length} steps per stage")
                    if use_dist_curriculum:
                        for i, dist in enumerate(self.curriculum_distributions):
                            print(f"  Stage {i+1} dist: {dist.name}")
                    if use_target_curriculum:
                        for i, tgt in enumerate(self.curriculum_target_functions):
                            print(f"  Stage {i+1} target: {getattr(tgt, 'expression', repr(tgt))}")
                    print()

            for step in pbar:
                # Update curriculum stage if using curriculum learning
                if use_curriculum:
                    new_stage = min(step // stage_length, num_stages - 1)

                    # Check if we need to switch stages
                    if new_stage != current_stage:
                        current_stage = new_stage
                        labels = []
                        if use_dist_curriculum:
                            labels.append(f"dist '{self.curriculum_distributions[current_stage].name}'")
                        if use_target_curriculum:
                            tgt = self.curriculum_target_functions[current_stage]
                            labels.append(f"target '{getattr(tgt, 'expression', repr(tgt))}'")
                        print(f"\n--- Curriculum Stage {current_stage + 1}/{num_stages}: "
                              f"Switching to {', '.join(labels)} ---")

                    # Temporarily swap sample distribution for this stage
                    if use_dist_curriculum:
                        original_sample_dist = self.sample_distribution
                        self.sample_distribution = self.curriculum_distributions[current_stage]
                    # Temporarily swap target function for this stage
                    if use_target_curriculum:
                        original_target_function = self.target_function
                        self.target_function = self.curriculum_target_functions[current_stage]

                    # Track the stage
                    results['curriculum_info']['stage_history'].append(current_stage)

                # Training step
                train_loss, train_metric = self.train_step()
                results[f'train_{metric_name}'].append(train_metric)

                # Restore originals after train step. Eval below sees the
                # *final* distribution / target (used for clean test loss).
                if use_curriculum:
                    if use_dist_curriculum:
                        self.sample_distribution = original_sample_dist
                    if use_target_curriculum:
                        self.target_function = original_target_function

                # Evaluation
                if step % test_every == 0 or step == max_steps - 1:
                    test_loss, test_metric = self.compute_loss_on_distribution(
                        self.loss_distribution,
                        num_samples=None if compute_exact else test_sample_size
                    )
                    results['test_losses'].append(test_loss)
                    results[f'test_{metric_name}'].append(test_metric)
                    results['test_steps'].append(step)

                    # Evaluate the "hinted" loss = the loss we're currently
                    # *training* against. For dist-curriculum that's the
                    # current stage's distribution; for target-curriculum it's
                    # the loss against the current stage's target (computed on
                    # the loss distribution).
                    if use_target_curriculum:
                        # Swap to current stage target, compute, swap back.
                        _saved_target = self.target_function
                        self.target_function = self.curriculum_target_functions[current_stage]
                        eval_dist = (self.curriculum_distributions[current_stage]
                                     if use_dist_curriculum else self.loss_distribution)
                        hinted_loss, hinted_metric = self.compute_loss_on_distribution(
                            eval_dist,
                            num_samples=None if compute_exact else test_sample_size
                        )
                        self.target_function = _saved_target
                    elif use_dist_curriculum:
                        hinted_loss, hinted_metric = self.compute_loss_on_distribution(
                            self.curriculum_distributions[current_stage],
                            num_samples=None if compute_exact else test_sample_size
                        )
                    else:
                        # For non-curriculum training, hinted = clean (same distribution)
                        hinted_loss, hinted_metric = test_loss, test_metric
                    results['hinted_test_losses'].append(hinted_loss)
                    results[f'hinted_test_{metric_name}'].append(hinted_metric)

                    # Compute and store projections
                    if calculate_projections:
                        # Pick the distribution to sample projection points from.
                        # In "hinted" mode under *distribution* curriculum, we
                        # sample from the current stage distribution. In target-
                        # curriculum mode the input distribution doesn't change,
                        # so projections are always against self.loss_distribution.
                        if (self.projection_distribution_mode == "hinted"
                                and use_dist_curriculum):
                            proj_dist = self.curriculum_distributions[current_stage]
                        else:
                            proj_dist = self.loss_distribution
                        with torch.no_grad():
                            if use_targeted_projections and use_exact_projections:
                                # Targeted + exact: use pre-computed targeted basis values
                                # Note: exact mode only used for n_vars <= 16; in that
                                # case proj_dist == loss_distribution and the cached
                                # points/basis values are valid for "loss" mode. For
                                # "hinted" mode we always go through the sampling path
                                # below.
                                if self.projection_distribution_mode == "hinted" and use_curriculum:
                                    sample_points = proj_dist.sample(projection_sample_size)
                                    network_values = self.network(sample_points)
                                    sample_fourier_values = self.harmonics.fourier_basis_targeted(
                                        sample_points, self.projection_indices)
                                    projections = torch.mean(network_values.unsqueeze(1) * sample_fourier_values, dim=0)
                                else:
                                    network_values = self.network(points_for_eval)
                                    projections = torch.mean(network_values.unsqueeze(1) * fourier_values, dim=0)
                            elif use_targeted_projections:
                                # Targeted + sampling: compute only specific basis functions
                                sample_points = proj_dist.sample(projection_sample_size)
                                network_values = self.network(sample_points)
                                sample_fourier_values = self.harmonics.fourier_basis_targeted(
                                    sample_points, self.projection_indices)
                                projections = torch.mean(network_values.unsqueeze(1) * sample_fourier_values, dim=0)
                            elif use_exact_projections:
                                # Legacy exact: all basis functions for small n_vars
                                network_values = self.network(points_for_eval)
                                projections = torch.mean(network_values.unsqueeze(1) * fourier_values, dim=0)
                            else:
                                # Legacy sampling: sequential subset of basis functions
                                sample_points = proj_dist.sample(projection_sample_size)
                                network_values = self.network(sample_points)
                                max_basis_functions = min(self.max_fourier_basis, 2 ** self.target_function.n_vars)
                                sample_fourier_values = self.harmonics.fourier_basis_subset(sample_points, max_basis_functions)
                                projections = torch.mean(network_values.unsqueeze(1) * sample_fourier_values, dim=0)
                        results['projection_history'].append(projections)

                        # Additionally compute "hinted" projections under the
                        # current-stage distribution (independent of the main
                        # projection_distribution_mode). Used to track how well
                        # the network matches a target basis function on the
                        # *training* distribution when the main projections are
                        # evaluated on the clean/unhinted distribution.
                        if self.hinted_projection_indices is not None:
                            if use_dist_curriculum:
                                hinted_dist = self.curriculum_distributions[current_stage]
                            else:
                                hinted_dist = self.loss_distribution
                            with torch.no_grad():
                                h_sample_points = hinted_dist.sample(projection_sample_size)
                                h_network_values = self.network(h_sample_points)
                                h_fourier_values = self.harmonics.fourier_basis_targeted(
                                    h_sample_points, self.hinted_projection_indices)
                                hinted_projections = torch.mean(
                                    h_network_values.unsqueeze(1) * h_fourier_values, dim=0)
                            results['hinted_projection_history'].append(hinted_projections)

                    # Snapshot first-layer weights for interpretability
                    if self.track_first_layer:
                        first_linear = self.network.network[0]  # nn.Linear
                        results['first_layer_weight_history'].append(
                            first_linear.weight.detach().clone().cpu()
                        )
                        results['first_layer_bias_history'].append(
                            first_linear.bias.detach().clone().cpu()
                        )
                        results['first_layer_steps'].append(step)

                    # Set up progress bar labels based on mode
                    metric_label = 'acc' if self.compute_accuracy else 'err'
                    postfix = {
                        'train_loss': f'{train_loss:.6f}',
                        f'train_{metric_label}': f'{train_metric:.3f}',
                        'test_loss': f'{test_loss:.6f}',
                        f'test_{metric_label}': f'{test_metric:.3f}'
                    }
                    if use_curriculum:
                        postfix[f'hinted_{metric_label}'] = f'{hinted_metric:.3f}'
                    pbar.set_postfix(postfix)

                    # Periodic checkpoint
                    if _checkpoint_path and step > 0 and step % checkpoint_every == 0:
                        cur_stage = current_stage if use_curriculum else None
                        cur_stage_len = stage_length if use_curriculum else None
                        self.save_checkpoint(_checkpoint_path, results, step,
                                             max_steps, cur_stage, cur_stage_len)

                    # Check stopping criterion
                    if target_error is not None and test_loss <= target_error:
                        print(f"Reached target error {target_error} at step {step}")
                        break

                # Check wall-clock deadline — proactive checkpoint before SLURM kills us
                if wall_deadline and time.time() >= wall_deadline:
                    print(f"\nApproaching wall time limit — will checkpoint and exit.")
                    self._checkpoint_and_exit = True

                # Check SIGUSR1 flag — save checkpoint and return partial results
                if self._checkpoint_and_exit:
                    print(f"Checkpointing at step {step} and exiting...")
                    if _checkpoint_path:
                        cur_stage = current_stage if use_curriculum else None
                        cur_stage_len = stage_length if use_curriculum else None
                        self.save_checkpoint(_checkpoint_path, results, step,
                                             max_steps, cur_stage, cur_stage_len)
                    # Move projection tensors to CPU for portable serialization
                    if 'projection_history' in results:
                        results['projection_history'] = [
                            p.cpu() if isinstance(p, torch.Tensor) else p
                            for p in results['projection_history']
                        ]
                    if 'hinted_projection_history' in results:
                        results['hinted_projection_history'] = [
                            p.cpu() if isinstance(p, torch.Tensor) else p
                            for p in results['hinted_projection_history']
                        ]
                    results['loss_history'] = self.loss_history
                    results['final_step'] = self.step_count
                    results['interrupted'] = True
                    if use_targeted_projections:
                        results['projection_mode'] = 'targeted'
                        results['projection_labels'] = self.projection_labels
                        results['projection_indices'] = self.projection_indices
                    else:
                        results['projection_mode'] = 'sequential'
                    if self.hinted_projection_indices is not None:
                        results['hinted_projection_labels'] = self.hinted_projection_labels
                        results['hinted_projection_indices'] = self.hinted_projection_indices
                    return results

        finally:
            # Restore original signal handler
            signal.signal(signal.SIGUSR1, old_handler)

        # Move projection tensors to CPU for portable serialization
        if 'projection_history' in results:
            results['projection_history'] = [
                p.cpu() if isinstance(p, torch.Tensor) else p
                for p in results['projection_history']
            ]
        if 'hinted_projection_history' in results:
            results['hinted_projection_history'] = [
                p.cpu() if isinstance(p, torch.Tensor) else p
                for p in results['hinted_projection_history']
            ]
        results['loss_history'] = self.loss_history
        results['final_step'] = self.step_count

        # Store projection metadata
        if use_targeted_projections:
            results['projection_mode'] = 'targeted'
            results['projection_labels'] = self.projection_labels
            results['projection_indices'] = self.projection_indices
        else:
            results['projection_mode'] = 'sequential'
        if self.hinted_projection_indices is not None:
            results['hinted_projection_labels'] = self.hinted_projection_labels
            results['hinted_projection_indices'] = self.hinted_projection_indices

        # Clean up checkpoint on successful completion
        if _checkpoint_path and os.path.exists(_checkpoint_path):
            os.remove(_checkpoint_path)
            print("Training completed — checkpoint removed.")

        return results


def plot_training_comparison(results1: Dict[str, Any], learner1: "BooleanFunctionLearner",
                           results2: Dict[str, Any], learner2: "BooleanFunctionLearner",
                           title: str = "Training Comparison",
                           output_dir: str = "."):
    """Plot comparison of two training runs with systematic labeling."""

    # --- 1. Descriptive Labels and Titles ---
    # It is assumed D is the same for both learners, which is typical for comparison.
    if learner1.loss_distribution.name != learner2.loss_distribution.name:
        print("Warning: Comparing experiments with different loss distributions (D).")
    loss_dist_name = learner1.loss_distribution.name
    target_func_expr = learner1.target_function.expression

    # Determine whether training computed accuracy or error
    compute_accuracy = results1.get('compute_accuracy', True)  # Default to True for backward compatibility
    
    # ALWAYS display accuracy in plots, regardless of what was computed during training
    metric_type = "Accuracy"

    # Legend labels describe the key difference between the two experiments: D'.
    label1 = f"Sampled from D'={learner1.sample_distribution.name}"
    label2 = f"Sampled from D'={learner2.sample_distribution.name}"

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14))

    # --- 2. Main Title for the whole figure ---
    training_objective = "Accuracy" if compute_accuracy else "Loss"
    main_title = (f"{title}: Learning '{target_func_expr}'\n"
                  f"Training w.r.t. {training_objective} | Loss calculated w.r.t. D={loss_dist_name} | Displaying: {metric_type}")
    fig.suptitle(main_title, fontsize=16)

    # Determine metric keys based on compute_accuracy flag, but convert to accuracy for plotting
    metric_key = 'test_accuracies' if compute_accuracy else 'test_errors'

    # --- 3. Subplot 1: Test Loss ---
    ax1.plot(results1['test_steps'], results1['test_losses'], 'o-', label=label1, markersize=4)
    ax1.plot(results2['test_steps'], results2['test_losses'], 's-', label=label2, markersize=4)
    ax1.set_yscale('log')
    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel("Test Loss (on all of D)")
    ax1.legend()
    ax1.set_title("Test Loss")
    ax1.grid(True, alpha=0.3)
    
    # --- 4. Subplot 2: Test Accuracy ---
    if metric_key in results1 and metric_key in results2:
        # Convert error to accuracy for plotting if necessary
        values1 = results1[metric_key] if compute_accuracy else [1.0 - err for err in results1[metric_key]]
        values2 = results2[metric_key] if compute_accuracy else [1.0 - err for err in results2[metric_key]]
        
        ax2.plot(results1['test_steps'], values1, 'o-', label=label1, markersize=4)
        ax2.plot(results2['test_steps'], values2, 's-', label=label2, markersize=4)
        ax2.set_xlabel('Training Steps')
        ax2.set_ylabel(f"Test {metric_type} (on all of D)")
        ax2.legend()
        ax2.set_title(f"Test {metric_type}")
        ax2.grid(True, alpha=0.3)
        
        # Set y-axis limits for accuracy (always between 0 and 1)
        ax2.set_ylim([-0.05, 1.05])  # Accuracy is between 0 and 1, with small padding
    
    # --- 5. Subplot 3: Training Loss ---
    ax3.plot(results1['loss_history'], label=label1, alpha=0.7)
    ax3.plot(results2['loss_history'], label=label2, alpha=0.7)
    ax3.set_yscale('log')
    ax3.set_xlabel('Training Steps')
    ax3.set_ylabel("Training Loss (on batches from D')")
    ax3.legend()
    ax3.set_title("Training Loss")
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout(rect=[0, 0, 1, 0.95])  # Adjust layout for suptitle
    
    # --- 5. Save the plot ---
    os.makedirs(output_dir, exist_ok=True)
    safe_title = title.replace(" ", "_").replace(":", "").replace("/", "_")
    save_path = os.path.join(output_dir, f"training_comparison_{safe_title}.png")
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training comparison plot saved to: {save_path}")
    plt.close()  # Close to free memory


def plot_aggregated_training_comparison(
    *args,
    cases: List[tuple] = None,
    title: str = "Aggregated Training Comparison",
    output_dir: str = ".",
    case_labels: List[str] = None,
    skip_accuracy: bool = False):
    """Plots a comparison of N sets of experiment runs, showing mean and std dev.

    Can be called in two ways:
      - Old 2-case style: plot_aggregated_training_comparison(results1, learner1, results2, learner2, ...)
      - New N-case style: plot_aggregated_training_comparison(cases=[(results1, learner1), ...], ...)
    """
    # Handle backward-compatible 2-case calling convention
    if cases is None:
        if len(args) >= 4:
            cases = [(args[0], args[1]), (args[2], args[3])]
            # Check if title/output_dir were passed positionally
            if len(args) >= 5:
                title = args[4]
            if len(args) >= 6:
                output_dir = args[5]
        else:
            raise ValueError("Must provide either cases=[(results, learner), ...] or 4 positional args")

    COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f']

    # --- 1. Descriptive Labels and Titles ---
    first_results, first_learner = cases[0]
    loss_dist_name = first_learner.loss_distribution.name
    target_func_expr = first_learner.target_function.expression

    compute_accuracy = first_results[0].get('compute_accuracy', True)
    metric_type = "Accuracy"

    def _clip(s, maxlen=60):
        return s if len(s) <= maxlen else s[:maxlen-3] + "..."

    if case_labels is not None:
        labels = [f"D'={lbl}" for lbl in case_labels]
    else:
        labels = [f"D'={_clip(learner.sample_distribution.name, 40)}" for _, learner in cases]

    n_subplots = 2 if skip_accuracy else 3
    fig, axes = plt.subplots(n_subplots, 1, figsize=(12, 5 * n_subplots))
    if n_subplots == 2:
        ax1, ax3 = axes  # test loss, training loss (skip accuracy)
        ax2 = None
    else:
        ax1, ax2, ax3 = axes
    training_objective = "Accuracy" if compute_accuracy else "Loss"
    short_title = _shorten_expression(title)
    short_expr = _shorten_expression(target_func_expr)
    main_title = (f"{short_title}\n"
                  f"Target: '{_clip(short_expr, 80)}', {len(first_results)} runs, "
                  f"Training w.r.t. {training_objective} | Loss w.r.t. D={_clip(loss_dist_name, 40)}")
    if not skip_accuracy:
        main_title += f" | Displaying: {metric_type}"
    fig.suptitle(main_title, fontsize=14)

    # --- 2. Process and Plot Helper ---
    def process_and_plot(ax, results_list, label, p_color, metric_key, steps_key, convert_error_to_accuracy=False):
        if not results_list:
            return

        steps = results_list[0][steps_key]
        all_metrics = []
        for res in results_list:
            if len(res[metric_key]) == len(steps):
                values = res[metric_key]
                if convert_error_to_accuracy:
                    values = [1.0 - err for err in values]
                all_metrics.append(values)

        if not all_metrics:
            print(f"Warning: No valid data for metric '{metric_key}' in '{label}'")
            return

        metrics_np = np.array(all_metrics)
        mean = np.mean(metrics_np, axis=0)
        std = np.std(metrics_np, axis=0)

        ax.plot(steps, mean, color=p_color, label=label)
        ax.fill_between(steps, mean - std, mean + std, color=p_color, alpha=0.15)

    test_metric_key = 'test_accuracies' if compute_accuracy else 'test_errors'

    # --- 3. Subplot 1: Test Loss ---
    for i, (results_list, learner) in enumerate(cases):
        process_and_plot(ax1, results_list, labels[i], COLORS[i % len(COLORS)], 'test_losses', 'test_steps')

    ax1.set_yscale('log')
    ax1.set_xlabel('Training Steps')
    ax1.set_ylabel("Test Loss (on all of D)")
    ax1.legend(fontsize=9)
    ax1.set_title("Mean Test Loss with Std. Dev. Shading")
    ax1.grid(True, alpha=0.3)

    # --- 4. Subplot 2: Test Accuracy ---
    if not skip_accuracy:
        has_metric = all(test_metric_key in results_list[0] for results_list, _ in cases)
        if has_metric:
            convert_to_accuracy = not compute_accuracy
            for i, (results_list, learner) in enumerate(cases):
                process_and_plot(ax2, results_list, labels[i], COLORS[i % len(COLORS)], test_metric_key, 'test_steps', convert_to_accuracy)

            ax2.set_xlabel('Training Steps')
            ax2.set_ylabel(f"Test {metric_type} (on all of D)")
            ax2.legend(fontsize=9)
            ax2.set_title(f"Mean Test {metric_type} with Std. Dev. Shading")
            ax2.grid(True, alpha=0.3)
            ax2.set_ylim([-0.05, 1.05])

    # --- 5. Subplot 3: Training Loss ---
    for i, (results_list, learner) in enumerate(cases):
        ax3.plot(results_list[0]['loss_history'], color=COLORS[i % len(COLORS)], alpha=0.7, label=f"{labels[i]} (sample run)")
    ax3.set_yscale('log')
    ax3.set_xlabel('Training Steps')
    ax3.set_ylabel("Training Loss (on batches from D')")
    ax3.legend(fontsize=9)
    ax3.set_title("Training Loss (Sample Run)")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    # --- 6. Save the plot ---
    os.makedirs(output_dir, exist_ok=True)
    safe_title = title.replace(" ", "_").replace(":", "").replace("/", "_")
    # Truncate filename to avoid OS filename length limits
    max_name_len = 200
    fname = f"aggregated_comparison_{safe_title}.png"
    if len(fname) > max_name_len:
        fname = fname[:max_name_len - 4] + ".png"
    save_path = os.path.join(output_dir, fname)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Aggregated training comparison plot saved to: {save_path}")
    plt.close()


def plot_first_layer_evolution(results: Dict[str, Any],
                               learner: "BooleanFunctionLearner",
                               title: str = "First Layer Evolution",
                               output_dir: str = ".",
                               variable_labels: List[str] = None):
    """Visualize what the first hidden layer is picking up over training.

    Two side-by-side panels:
      (a) Heatmap: per-input-variable importance ‖W[:, j]‖₂ over training steps.
          Rows = input variables (1..n_vars), columns = test steps. Brighter
          cells indicate variables the network puts more weight on.
      (b) Line plot: same data as the heatmap, one line per input variable.
          Helpful for seeing the *order* in which variables are picked up.

    Requires the learner to have been trained with `track_first_layer=True`.

    Args:
        variable_labels: Optional list of labels for each input dimension.
            If None, defaults to x1, x2, ..., xN.
    """
    history = results.get('first_layer_weight_history')
    steps = results.get('first_layer_steps')
    if not history or not steps:
        print(f"Warning: No first_layer_weight_history for '{title}'. Skipping.")
        return

    # Stack history into a (T, width, n_input) tensor and reduce to (T, n_input).
    stacked = torch.stack([w.float() for w in history])  # (T, width, n_input)
    var_norms = stacked.norm(dim=1).cpu().numpy()  # (T, n_input)
    n_vars = var_norms.shape[1]
    steps_arr = np.asarray(steps)

    if variable_labels is None:
        variable_labels = [f"x{j+1}" for j in range(n_vars)]

    fig, (ax_hm, ax_line) = plt.subplots(1, 2, figsize=(16, max(5, n_vars * 0.18)))

    # --- (a) Heatmap ---
    im = ax_hm.imshow(
        var_norms.T,
        aspect='auto',
        origin='lower',
        cmap='viridis',
        extent=[steps_arr[0], steps_arr[-1], 0.5, n_vars + 0.5],
    )
    ax_hm.set_xlabel('Training step')
    ax_hm.set_ylabel('Input variable')
    ax_hm.set_title(f"{title}\n‖W[:, j]‖₂ heatmap")
    cbar = fig.colorbar(im, ax=ax_hm)
    cbar.set_label('‖W[:, j]‖₂')
    # Label heatmap y-axis with variable labels
    ax_hm.set_yticks(range(1, n_vars + 1))
    ax_hm.set_yticklabels(variable_labels, fontsize=max(5, min(8, 200 // n_vars)))

    # --- (b) Line plot ---
    cmap = plt.get_cmap('tab20', n_vars)
    for j in range(n_vars):
        ax_line.plot(steps_arr, var_norms[:, j], color=cmap(j),
                     lw=1.0, alpha=0.85, label=variable_labels[j])
    ax_line.set_xlabel('Training step')
    ax_line.set_ylabel('‖W[:, j]‖₂')
    ax_line.set_title('per-variable first-layer norm')
    ax_line.grid(True, alpha=0.3)
    ncol = 2 if n_vars <= 30 else 3
    ax_line.legend(fontsize=max(5, min(7, 180 // n_vars)), ncol=ncol, loc='best')

    fig.suptitle(title, fontsize=13)
    fig.tight_layout(rect=[0, 0, 1, 0.97])

    os.makedirs(output_dir, exist_ok=True)
    safe_title = title.replace(" ", "_").replace(":", "").replace("/", "_")
    save_path = os.path.join(output_dir, f"first_layer_evolution_{safe_title}.png")
    plt.savefig(save_path, dpi=200, bbox_inches='tight')
    print(f"First-layer evolution plot saved to: {save_path}")
    plt.close()


def plot_projection_evolution(results: Dict[str, Any],
                              learner: "BooleanFunctionLearner",
                              basis_functions_to_plot: List[str],
                              title: str = "Projection Evolution",
                              output_dir: str = ".",
                              sample_size: int = 10000):
    """Plot the evolution of projection coefficients during training."""
    
    target_function = learner.target_function
    loss_distribution = learner.loss_distribution

    # Check if projection history was actually computed during training
    if 'projection_history' not in results or len(results['projection_history']) == 0:
        print(f"Warning: No projection history available for {title}. Skipping projection evolution plot.")
        print(f"(Projection computation should now be available for all n_vars, current: {target_function.n_vars})")
        return

    harmonics = SphericalHarmonics(target_function.n_vars, target_function.domain)

    # Determine if results use targeted projections
    is_targeted = results.get('projection_mode') == 'targeted'

    if is_targeted:
        # Targeted mode: projection history indices correspond to projection_labels
        stored_labels = results.get('projection_labels', basis_functions_to_plot)
        stored_indices = results.get('projection_indices', [])
        # Filter to requested basis functions
        valid_labels = []
        valid_history_indices = []
        for bf in basis_functions_to_plot:
            if bf in stored_labels:
                valid_labels.append(bf)
                valid_history_indices.append(stored_labels.index(bf))
        if not valid_labels:
            print(f"Warning: No matching basis functions for {title}. Skipping.")
            return
        _, global_indices = get_basis_function_info(target_function.n_vars, valid_labels)
        target_proj = harmonics.project_function(
            target_function, loss_distribution,
            num_samples=sample_size if target_function.n_vars > 16 else None,
            target_indices=global_indices)
    else:
        # Legacy sequential mode
        if target_function.n_vars <= 16:
            target_proj = harmonics.project_function(target_function, loss_distribution,
                                                    max_fourier_basis=learner.max_fourier_basis)
        else:
            target_proj = harmonics.project_function(target_function, loss_distribution,
                                                    num_samples=sample_size,
                                                    max_fourier_basis=learner.max_fourier_basis)
        labels_all, indices_all = get_basis_function_info(target_function.n_vars, basis_functions_to_plot)
        projection_history = torch.stack(results['projection_history'])
        n_available_basis = projection_history.shape[1]
        valid_labels = []
        valid_history_indices = []
        for label, index in zip(labels_all, indices_all):
            if index < n_available_basis:
                valid_labels.append(label)
                valid_history_indices.append(index)
        if not valid_labels:
            print(f"Warning: No valid basis functions for {title}. Skipping.")
            return

    # Extract the projection history
    projection_history = torch.stack(results['projection_history'])

    plt.figure(figsize=(14, 8))

    colors = plt.cm.tab10(np.linspace(0, 1, min(len(valid_labels), 10)))

    for i, (label, hist_idx) in enumerate(zip(valid_labels, valid_history_indices)):
        color = colors[i % len(colors)]
        if is_targeted:
            target_coeff = target_proj[i].item()
        else:
            if hist_idx < len(target_proj):
                target_coeff = target_proj[hist_idx].item()
            else:
                target_coeff = None

        short_label = _shorten_expression(label)
        if target_coeff is not None:
            plt.axhline(y=target_coeff, linestyle='--', color=color, alpha=0.8,
                        label=f"Target: {short_label} ({target_coeff:.2f})")

        learned_coeffs = projection_history[:, hist_idx]
        plt.plot(results['test_steps'], learned_coeffs.detach().cpu().numpy(), marker='o',
                 markersize=4, linestyle='-', color=color, label=f"Learned: {short_label}")

    plt.xlabel("Training Steps")
    plt.ylabel("Projection Coefficient")

    def _clip(s, maxlen=60):
        return s if len(s) <= maxlen else s[:maxlen-3] + "..."

    short_expr = _shorten_expression(target_function.expression)
    plot_title = (f"{title}: {_clip(short_expr, 80)}\n"
                  f"(Loss D={_clip(loss_distribution.name, 40)}, Sample D'={_clip(learner.sample_distribution.name, 40)})")
    plt.title(plot_title)

    # Place legend outside of the plot
    plt.legend(bbox_to_anchor=(1.04, 1), loc="upper left", fontsize=9)
    plt.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.tight_layout(rect=[0, 0, 0.85, 1]) # Adjust layout to make room for legend

    os.makedirs(output_dir, exist_ok=True)
    safe_title = title.replace(" ", "_").replace(":", "").replace("/", "_")
    # Add D' name to filename to distinguish between plots in the same folder
    # Sanitize and limit the distribution name length to avoid filesystem issues
    d_prime_raw = learner.sample_distribution.name
    d_prime_name = (d_prime_raw.replace("(", "_").replace(")", "").replace("*","")
                    .replace(", ","_").replace("/", "_").replace("^", "").replace("-", "_"))
    # Truncate if too long and add hash for uniqueness
    if len(d_prime_name) > 50:
        import hashlib
        name_hash = hashlib.md5(d_prime_raw.encode()).hexdigest()[:8]
        d_prime_name = d_prime_name[:42] + "_" + name_hash
    
    fname = f"projection_evolution_{safe_title}_{d_prime_name}.png"
    if len(fname) > 200:
        fname = fname[:196] + ".png"
    save_path = os.path.join(output_dir, fname)

    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Projection evolution plot saved to: {save_path}")
    plt.close()


def _shorten_expression(expr: str, max_vars: int = 4) -> str:
    """Shorten long monomial expressions for display.

    Examples:
        'x1*x2*x3' -> 'x1*x2*x3'  (short enough)
        'x1*x2*x3*x4*x5*x6*x7' -> 'x1*x2*...*x7'
        'x1*x2*x3+x8*x9*x10' -> 'x1*...*x3+x8*...*x10'
    """
    # Handle sums of monomials
    if '+' in expr:
        terms = expr.split('+')
        return '+'.join(_shorten_expression(t.strip(), max_vars) for t in terms)

    # Handle XOR expressions
    if ' XOR ' in expr:
        parts = expr.split(' XOR ')
        if len(parts) > max_vars:
            return f"{parts[0]} XOR {parts[1]} XOR ... XOR {parts[-1]}"
        return expr

    # Handle product monomials
    factors = expr.split('*')
    if len(factors) <= max_vars:
        return expr
    return f"{factors[0]}*{factors[1]}*...*{factors[-1]}"


def _get_stage_transitions(results: Dict[str, Any]) -> List[int]:
    """Extract step indices where curriculum stage transitions occur.

    Returns a list of step indices at which the stage changed.
    """
    stage_history = results.get('curriculum_info', {}).get('stage_history', [])
    if not stage_history:
        return []
    transitions = []
    for i in range(1, len(stage_history)):
        if stage_history[i] != stage_history[i - 1]:
            transitions.append(i)
    return transitions


def plot_curriculum_comparison(
    results_list_direct: List[Dict[str, Any]],
    results_list_curriculum: List[Dict[str, Any]],
    target_expression: str,
    d: int,
    output_dir: str = ".",
    compute_accuracy: Optional[bool] = None,
    additional_curricula: Optional[List[Dict[str, Any]]] = None,
    n_vars: int = None,
    num_stages: int = None,
    curriculum_label: str = None):
    """Plot curriculum vs direct training comparison with clean labels.

    Args:
        results_list_direct: List of result dicts from direct training runs.
        results_list_curriculum: List of result dicts from curriculum training runs.
        target_expression: String expression for the target function (e.g. "x1*x2*x3").
        d: The dimension (number of data variables).
        output_dir: Directory to save the plot.
        compute_accuracy: If None, inferred from results.
        additional_curricula: Optional list of dicts, each with keys:
            "label": str, "results_list": List[Dict], "color_clean": str,
            "color_hinted": str, "color_train": str (optional).
        n_vars: Total input dimension (if None, uses 2*d for backward compat).
        num_stages: Number of curriculum stages (if None, uses d).
        curriculum_label: Label for the curriculum (if None, uses "Curriculum").
    """
    if compute_accuracy is None:
        compute_accuracy = results_list_direct[0].get('compute_accuracy', True)

    n = n_vars if n_vars is not None else 2 * d
    stages = num_stages if num_stages is not None else d
    cur_label = curriculum_label if curriculum_label is not None else "Curriculum"
    label_direct = "Direct Training"
    label_curriculum = f"{cur_label} ({stages} stages)"

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(12, 14))

    training_objective = "Accuracy" if compute_accuracy else "Loss"
    short_expr = _shorten_expression(target_expression)
    main_title = (f"{cur_label} vs Direct Training: f(x) = {short_expr}\n"
                  f"d = {d}, n = {n} | Evaluated on clean distribution | "
                  f"Training w.r.t. {training_objective}")
    fig.suptitle(main_title, fontsize=14)

    # --- Helper to process and plot mean/std ---
    def process_and_plot(ax, results_list, label, color, metric_key, steps_key,
                         convert_error_to_accuracy=False, linestyle='-', linewidth=1.5):
        if not results_list:
            return
        steps = results_list[0][steps_key]
        all_metrics = []
        for res in results_list:
            if len(res[metric_key]) == len(steps):
                values = res[metric_key]
                if convert_error_to_accuracy:
                    values = [1.0 - v for v in values]
                all_metrics.append(values)
        if not all_metrics:
            return
        metrics_np = np.array(all_metrics)
        mean = np.mean(metrics_np, axis=0)
        std = np.std(metrics_np, axis=0)
        ax.plot(steps, mean, color=color, label=label, linestyle=linestyle, linewidth=linewidth)
        ax.fill_between(steps, mean - std, mean + std, color=color, alpha=0.15)

    test_metric_key = 'test_accuracies' if compute_accuracy else 'test_errors'
    hinted_metric_key = 'hinted_test_accuracies' if compute_accuracy else 'hinted_test_errors'

    # Check if hinted data is available
    has_hinted = (results_list_curriculum and
                  'hinted_test_losses' in results_list_curriculum[0] and
                  len(results_list_curriculum[0]['hinted_test_losses']) > 0)

    # Get stage transitions for vertical lines
    transitions = _get_stage_transitions(results_list_curriculum[0]) if results_list_curriculum else []

    def add_stage_lines(ax):
        for t_step in transitions:
            ax.axvline(x=t_step, color='gray', linestyle='--', alpha=0.5)
        if transitions:
            ax.axvline(x=transitions[0], color='gray', linestyle='--', alpha=0.0, label='Stage transition')
        # Add stage lines for additional curricula
        if additional_curricula:
            for ac in additional_curricula:
                ac_transitions = _get_stage_transitions(ac['results_list'][0]) if ac['results_list'] else []
                ac_color = ac.get('color_clean', 'green')
                for t_step in ac_transitions:
                    ax.axvline(x=t_step, color=ac_color, linestyle=':', alpha=0.35)
                if ac_transitions:
                    ax.axvline(x=ac_transitions[0], color=ac_color, linestyle=':', alpha=0.0,
                               label=f'{ac["label"]} transition')

    # --- Subplot 1: Test Loss ---
    def draw_loss_panel(ax):
        process_and_plot(ax, results_list_direct, label_direct, 'blue', 'test_losses', 'test_steps', linewidth=1.5)
        if has_hinted:
            process_and_plot(ax, results_list_curriculum, label_curriculum + ' (hinted)', 'orange',
                             'hinted_test_losses', 'test_steps', linestyle='--', linewidth=1.5)
        process_and_plot(ax, results_list_curriculum, label_curriculum + ' (clean)', 'red',
                         'test_losses', 'test_steps', linewidth=2.0)
        if additional_curricula:
            for ac in additional_curricula:
                ac_has_hinted = (ac['results_list'] and
                                 'hinted_test_losses' in ac['results_list'][0] and
                                 len(ac['results_list'][0]['hinted_test_losses']) > 0)
                if ac_has_hinted:
                    process_and_plot(ax, ac['results_list'], ac['label'] + ' (hinted)',
                                     ac['color_hinted'], 'hinted_test_losses', 'test_steps',
                                     linestyle='--', linewidth=1.5)
                process_and_plot(ax, ac['results_list'], ac['label'] + ' (clean)',
                                 ac['color_clean'], 'test_losses', 'test_steps', linewidth=2.0)
        add_stage_lines(ax)
        ax.set_yscale('log')
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Test Loss')
        ax.legend(fontsize=9)
        ax.set_title('Mean Test Loss with Std. Dev. Shading')
        ax.grid(True, alpha=0.3)

    draw_loss_panel(ax1)

    # --- Subplot 2: Test Accuracy ---
    has_accuracy_panel = (
        test_metric_key in results_list_direct[0]
        and test_metric_key in results_list_curriculum[0]
    )

    def draw_accuracy_panel(ax):
        convert_to_accuracy = not compute_accuracy
        process_and_plot(ax, results_list_direct, label_direct, 'blue', test_metric_key, 'test_steps',
                         convert_to_accuracy, linewidth=1.5)
        if has_hinted and hinted_metric_key in results_list_curriculum[0]:
            process_and_plot(ax, results_list_curriculum, label_curriculum + ' (hinted)', 'orange',
                             hinted_metric_key, 'test_steps', convert_to_accuracy, linestyle='--', linewidth=1.5)
        process_and_plot(ax, results_list_curriculum, label_curriculum + ' (clean)', 'red',
                         test_metric_key, 'test_steps', convert_to_accuracy, linewidth=2.0)
        if additional_curricula:
            for ac in additional_curricula:
                ac_has_hinted = (ac['results_list'] and
                                 'hinted_test_losses' in ac['results_list'][0] and
                                 len(ac['results_list'][0]['hinted_test_losses']) > 0)
                if ac_has_hinted and hinted_metric_key in ac['results_list'][0]:
                    process_and_plot(ax, ac['results_list'], ac['label'] + ' (hinted)',
                                     ac['color_hinted'], hinted_metric_key, 'test_steps',
                                     convert_to_accuracy, linestyle='--', linewidth=1.5)
                process_and_plot(ax, ac['results_list'], ac['label'] + ' (clean)',
                                 ac['color_clean'], test_metric_key, 'test_steps',
                                 convert_to_accuracy, linewidth=2.0)
        add_stage_lines(ax)
        ax.set_xlabel('Training Steps')
        ax.set_ylabel('Test Accuracy')
        ax.legend(fontsize=9)
        ax.set_title('Mean Test Accuracy with Std. Dev. Shading')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([-0.05, 1.05])

    if has_accuracy_panel:
        draw_accuracy_panel(ax2)

    # --- Subplot 3: Training Loss (sample run) with stage transitions ---
    ax3.plot(results_list_direct[0]['loss_history'], color='blue', alpha=0.7, label=f"{label_direct} (sample run)")
    ax3.plot(results_list_curriculum[0]['loss_history'], color='red', alpha=0.7, label=f"{label_curriculum} (sample run)")
    if additional_curricula:
        for ac in additional_curricula:
            ac_color = ac.get('color_train', ac['color_clean'])
            ax3.plot(ac['results_list'][0]['loss_history'], color=ac_color, alpha=0.7,
                     label=f"{ac['label']} (sample run)")
    add_stage_lines(ax3)
    ax3.set_yscale('log')
    ax3.set_xlabel('Training Steps')
    ax3.set_ylabel('Training Loss (per batch)')
    ax3.legend(fontsize=9)
    ax3.set_title('Training Loss (Sample Run)')
    ax3.grid(True, alpha=0.3)

    plt.tight_layout(rect=[0, 0, 1, 0.94])

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"curriculum_comparison_d{d}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Curriculum comparison plot saved to: {save_path}")
    plt.close(fig)

    # Also save standalone PDFs for just the test-loss and accuracy panels.
    fig_loss, ax_loss = plt.subplots(1, 1, figsize=(10, 6))
    draw_loss_panel(ax_loss)
    ax_loss.set_title(f"Test Loss: f(x) = {short_expr} (d={d}, n={n})")
    plt.tight_layout()
    loss_pdf = os.path.join(output_dir, f"curriculum_comparison_d{d}_test_loss.pdf")
    plt.savefig(loss_pdf, format='pdf', bbox_inches='tight')
    print(f"Test-loss PDF saved to: {loss_pdf}")
    plt.close(fig_loss)

    if has_accuracy_panel:
        fig_acc, ax_acc = plt.subplots(1, 1, figsize=(10, 6))
        draw_accuracy_panel(ax_acc)
        ax_acc.set_title(f"Test Accuracy: f(x) = {short_expr} (d={d}, n={n})")
        plt.tight_layout()
        acc_pdf = os.path.join(output_dir, f"curriculum_comparison_d{d}_accuracy.pdf")
        plt.savefig(acc_pdf, format='pdf', bbox_inches='tight')
        print(f"Accuracy PDF saved to: {acc_pdf}")
        plt.close(fig_acc)


def plot_curriculum_projection_evolution(
    results_direct: Dict[str, Any],
    results_curriculum: Dict[str, Any],
    learner_direct: "BooleanFunctionLearner",
    learner_curriculum: "BooleanFunctionLearner",
    basis_functions_to_plot: List[str],
    d: int,
    target_expression: str,
    output_dir: str = ".",
    sample_size: int = 10000):
    """Plot side-by-side Fourier coefficient evolution for direct vs curriculum training.

    Args:
        results_direct: Result dict from a single direct training run.
        results_curriculum: Result dict from a single curriculum training run.
        learner_direct: Learner used for direct training.
        learner_curriculum: Learner used for curriculum training.
        basis_functions_to_plot: List of basis function strings to plot.
        d: The parity degree.
        target_expression: Target function expression string.
        output_dir: Directory to save the plot.
        sample_size: Number of samples for projection computation on large n_vars.
    """
    # Check projection histories exist
    for name, res in [("Direct", results_direct), ("Curriculum", results_curriculum)]:
        if 'projection_history' not in res or len(res['projection_history']) == 0:
            print(f"Warning: No projection history for {name}. Skipping curriculum projection plot.")
            return

    target_function = learner_direct.target_function
    loss_distribution = learner_direct.loss_distribution
    n_vars = target_function.n_vars
    harmonics = SphericalHarmonics(n_vars, target_function.domain)

    # Determine if results use targeted projections
    is_targeted = results_direct.get('projection_mode') == 'targeted'

    if is_targeted:
        # Targeted mode: projections are indexed 0..N-1 corresponding to projection_labels
        plot_labels = results_direct.get('projection_labels', basis_functions_to_plot)
        plot_indices_in_history = list(range(len(plot_labels)))
        # Filter to only show requested basis functions
        if basis_functions_to_plot:
            filtered_labels = []
            filtered_history_indices = []
            for bf in basis_functions_to_plot:
                if bf in plot_labels:
                    filtered_labels.append(bf)
                    filtered_history_indices.append(plot_labels.index(bf))
            if filtered_labels:
                plot_labels = filtered_labels
                plot_indices_in_history = filtered_history_indices
        # Get global indices for target projection computation
        _, global_indices = get_basis_function_info(n_vars, plot_labels)
        # Compute target projections for these specific basis functions
        target_proj = harmonics.project_function(
            target_function, loss_distribution,
            num_samples=sample_size if n_vars > 16 else None,
            target_indices=global_indices)
    else:
        # Legacy sequential mode
        plot_labels = basis_functions_to_plot
        _, global_indices = get_basis_function_info(n_vars, plot_labels)
        plot_indices_in_history = global_indices
        # Compute target projections (legacy)
        if n_vars <= 16:
            target_proj_full = harmonics.project_function(
                target_function, loss_distribution,
                max_fourier_basis=learner_direct.max_fourier_basis)
        else:
            target_proj_full = harmonics.project_function(
                target_function, loss_distribution,
                num_samples=sample_size,
                max_fourier_basis=learner_direct.max_fourier_basis)
        target_proj = target_proj_full  # Will index into this below

    # Annotate prefix products as hints and full parity, with shortened labels
    annotated_labels = []
    for label in plot_labels:
        short = _shorten_expression(label)
        if label != "1" and all(v.startswith('x') for v in label.split('*')):
            var_indices = sorted([int(v[1:]) for v in label.split('*')])
            if var_indices == list(range(1, len(var_indices) + 1)):
                k = len(var_indices)
                if k == d:
                    annotated_labels.append(f"{short} (FULL PARITY)")
                elif k < d:
                    annotated_labels.append(f"{short} (hint {k})")
                else:
                    annotated_labels.append(short)
            else:
                annotated_labels.append(short)
        else:
            annotated_labels.append(short)

    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(20, 8), sharey=True)

    n = learner_direct.target_function.n_vars
    short_expr = _shorten_expression(target_expression)
    fig.suptitle(f"Fourier Coefficient Evolution: f(x) = {short_expr}\n"
                 f"Projected onto clean distribution | d = {d}, n = {n}",
                 fontsize=14)

    # Plot each panel
    for ax, res, learner, panel_title in [
        (ax_left, results_direct, learner_direct, "Direct Training"),
        (ax_right, results_curriculum, learner_curriculum, f"Right Curriculum ({d} stages)")
    ]:
        proj_history = torch.stack(res['projection_history'])
        n_available = proj_history.shape[1]

        colors = plt.cm.tab10(np.linspace(0, 1, min(len(plot_labels), 10)))

        for i, (label, ann_label, hist_idx) in enumerate(zip(plot_labels, annotated_labels, plot_indices_in_history)):
            if hist_idx >= n_available:
                continue

            color = colors[i % len(colors)]

            # Target horizontal line
            if is_targeted:
                target_coeff = target_proj[i].item()
            else:
                if hist_idx < len(target_proj):
                    target_coeff = target_proj[hist_idx].item()
                else:
                    target_coeff = None

            if target_coeff is not None:
                ax.axhline(y=target_coeff, linestyle='--', color=color, alpha=0.8,
                           label=f"Target: {ann_label} ({target_coeff:.2f})")

            # Learned coefficient evolution
            learned = proj_history[:, hist_idx].detach().cpu().numpy()
            ax.plot(res['test_steps'], learned, marker='o', markersize=3,
                    linestyle='-', color=color, label=f"Learned: {ann_label}")

        # Stage transitions for curriculum panel
        if res.get('curriculum_info', {}).get('used_curriculum', False):
            transitions = _get_stage_transitions(res)
            for t_step in transitions:
                ax.axvline(x=t_step, color='gray', linestyle='--', alpha=0.6)
            if transitions:
                ax.axvline(x=transitions[0], color='gray', linestyle='--', alpha=0.0, label='Stage transition')

        ax.set_xlabel("Training Steps")
        ax.set_title(panel_title)
        ax.legend(bbox_to_anchor=(0.5, -0.15), loc='upper center', ncol=2, fontsize=8)
        ax.grid(True, which='both', linestyle='--', linewidth=0.5)

    ax_left.set_ylabel("Projection Coefficient")

    plt.tight_layout(rect=[0, 0.05, 1, 0.92])

    os.makedirs(output_dir, exist_ok=True)
    save_path = os.path.join(output_dir, f"curriculum_projection_evolution_d{d}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Curriculum projection evolution plot saved to: {save_path}")
    plt.close()


# Sanity check experiment
def run_sanity_check():
    """
    Run the sanity check experiment:
    Learn f = x1*x2*x3*x4 for n=10
    Case a) D = D' = uniform({-1,1}^10)
    Case b) D = uniform({-1,1}^10), D' = 1/2 * uniform + 1/2 * D1
    where D1 is uniform over hypercube with x_i fixed for i > 4
    """
    print("Running Sanity Check Experiment")
    print("=" * 50)
    
    n_vars = 10
    
    # Create target function f = x1 * x2 * x3 * x4
    target_func = BooleanFunction("x1*x2*x3*x4", n_vars, "bipolar")
    
    # Create distributions
    dist_factory = BooleanDistribution(n_vars, "bipolar")
    uniform_dist = dist_factory.uniform()
    
    # Create D1: uniform over hypercube constrained to x_i with i > 4
    # Interpretation: D1 has some bias/constraint involving coordinates x5,...,x10
    # To make this interesting and different from uniform, let's create a distribution
    # that is biased towards certain patterns in x5,...,x10
    # For example: uniform over x1,x2,x3,x4 but biased on x5,...,x10
    d1_points = []
    # Create a biased distribution: preference for x5=x6=...=x10=1
    for x1_x4 in itertools.product([-1, 1], repeat=4):  # x1 through x4 uniform
        for x5_x10 in itertools.product([-1, 1], repeat=6):  # x5 through x10
            # Add bias: more weight to cases where most x_i (i>4) are positive
            n_positive = sum(1 for x in x5_x10 if x == 1)
            # Add multiple copies based on bias (more positive = more copies)
            n_copies = 1 + n_positive // 3  # Bias towards positive values
            for _ in range(n_copies):
                point = list(x1_x4) + list(x5_x10)
                d1_points.append(point)
    
    d1_dist = dist_factory.point_set(d1_points, name="D1_biased")
    
    # Create mixture distribution: 1/2 * uniform + 1/2 * D1
    mixture_dist = dist_factory.mixture([uniform_dist, d1_dist], [0.5, 0.5])
    
    print(f"Target function: f = x1*x2*x3*x4")
    print(f"Domain: {{-1,1}}^{n_vars}")
    print(f"Network: depth=3, width=20, lr=0.01, batch_size=32")
    print()
    
    # Experiment A: D = D' = uniform
    print("Experiment A: D = D' = uniform({-1,1}^10)")
    learner_a = BooleanFunctionLearner(
        target_function=target_func,
        loss_distribution=uniform_dist,
        sample_distribution=uniform_dist,
        network_depth=3,
        network_width=20,
        learning_rate=0.01,
        batch_size=32
    )
    
    results_a = learner_a.train(max_steps=2000, test_every=50)
    print(f"Final test loss: {results_a['test_losses'][-1]:.6f}")
    print()
    
    # Experiment B: D = uniform, D' = mixture
    print("Experiment B: D = uniform, D' = 1/2 * uniform + 1/2 * D1")
    learner_b = BooleanFunctionLearner(
        target_function=target_func,
        loss_distribution=uniform_dist,
        sample_distribution=mixture_dist,
        network_depth=3,
        network_width=20,
        learning_rate=0.01,
        batch_size=32
    )
    
    results_b = learner_b.train(max_steps=2000, test_every=50)
    print(f"Final test loss: {results_b['test_losses'][-1]:.6f}")
    print()
    
    # Plot comparisons
    plot_training_comparison(
        results_a, learner_a,
        results_b, learner_b,
        title="Sanity Check",
        output_dir="sanity_check_plots"
    )
    
    # Plot projection evolution
    basis_to_plot = ["1", "x1", "x1*x2", "x1*x2*x3*x4"]
    plot_projection_evolution(
        results_a, 
        learner_a, 
        basis_functions_to_plot=basis_to_plot,
        title="Projection Evolution",
        output_dir="sanity_check_plots"
    )
    plot_projection_evolution(
        results_b,
        learner_b,
        basis_functions_to_plot=basis_to_plot,
        title="Projection Evolution",
        output_dir="sanity_check_plots"
    )
    
    return results_a, results_b, learner_a, learner_b


def run_decision_trees_experiment():
    """
    Run the decision trees experiment:
    Learn f = decision tree of depth 4 for n=10
    Case a) D = D' = uniform({0,1}^10)
    Case b) D = uniform({0,1}^10), D' = 1/2 * uniform + 1/2 * D1
    where D1 is uniform over {0,1}^10 with exactly 4 ones and 6 zeros
    """
    print("Running Decision Trees Experiment")
    print("=" * 50)
    
    n_vars = 10
    tree_depth = 4
    
    # Create target function: specific decision tree of depth 4
    # This tree outputs 1 only when x1=x2=x3=x4=1, 0 otherwise
    target_func = DecisionTreeFunction.create_specific_tree(n_vars, domain="binary")
    
    # Create distributions
    dist_factory = BooleanDistribution(n_vars, "binary")
    uniform_dist = dist_factory.uniform()
    
    # Create D1: uniform over {0,1}^10 with exactly 4 ones and 6 zeros
    d1_dist = dist_factory.hamming_weight(target_weight=4, name="D1_Hamming4")
    
    # Create mixture distribution: 1/2 * uniform + 1/2 * D1
    mixture_dist = dist_factory.mixture([uniform_dist, d1_dist], [0.5, 0.5])
    
    print(f"Target function: Decision tree of depth {tree_depth}")
    print(f"Domain: {{0,1}}^{n_vars}")
    print(f"D1: Uniform over vectors with exactly 4 ones and 6 zeros")
    print(f"D1 has {len(d1_dist.all_points())} points out of {2**n_vars} total")
    print(f"Network: depth=3, width=128, lr=0.01, batch_size=64")
    print()
    
    # Experiment A: D = D' = uniform
    print("Experiment A: D = D' = uniform({0,1}^10)")
    learner_a = BooleanFunctionLearner(
        target_function=target_func,
        loss_distribution=uniform_dist,
        sample_distribution=uniform_dist,
        network_depth=3,
        network_width=128,
        learning_rate=0.01,
        batch_size=64
    )
    
    results_a = learner_a.train(max_steps=5000, test_every=100)
    print(f"Final test loss: {results_a['test_losses'][-1]:.6f}")
    print()
    
    # Experiment B: D = uniform, D' = mixture
    print("Experiment B: D = uniform, D' = 1/2 * uniform + 1/2 * D1")
    learner_b = BooleanFunctionLearner(
        target_function=target_func,
        loss_distribution=uniform_dist,
        sample_distribution=mixture_dist,
        network_depth=3,
        network_width=128,
        learning_rate=0.01,
        batch_size=64
    )
    
    results_b = learner_b.train(max_steps=5000, test_every=100)
    print(f"Final test loss: {results_b['test_losses'][-1]:.6f}")
    print()
    
    # Plot comparisons
    plot_training_comparison(
        results_a, learner_a,
        results_b, learner_b,
        title="Decision Trees Learning Comparison",
        output_dir="decision_trees_plots"
    )
    
    # Plot projection evolution for a subset of Walsh functions
    # Note: For decision trees, Walsh function analysis may not be as interpretable,
    # but we can still see how the network learns different frequency components
    basis_to_plot = ["1", "x1", "x2", "x1*x2", "x1*x2*x3", "x1*x2*x3*x4"]
    plot_projection_evolution(
        results_a, 
        learner_a, 
        basis_functions_to_plot=basis_to_plot,
        title="Projection Evolution (Uniform)",
        output_dir="decision_trees_plots"
    )
    plot_projection_evolution(
        results_b,
        learner_b,
        basis_functions_to_plot=basis_to_plot,
        title="Projection Evolution (Mixed)",
        output_dir="decision_trees_plots"
    )
    
    return results_a, results_b, learner_a, learner_b


if __name__ == "__main__":
    # Run decision trees experiment
    results_a, results_b, learner_a, learner_b = run_decision_trees_experiment()
