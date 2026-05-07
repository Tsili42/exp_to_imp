import torch
import torch.nn as nn

import random, math
import numpy as np

import itertools
from torch.utils.data import IterableDataset
from typing import Optional

def geometric_soft(T, total_iters, alpha=0.5):
    r = 2 ** (-alpha)                       # r in (0,1)
    weights = [r ** (T - k + 1) for k in range(1, T + 1)]
    Z = sum(weights)
    props = [w / Z for w in weights]
    iters = [int(p * total_iters) for p in props]
    # fix rounding, give remainder from last backwards
    rem = total_iters - sum(iters)
    for i in range(rem):
        iters[T-1 - (i % T)] += 1
    return iters

def biased_parity(n, k, n_samples, p=0.1, seed=42):
    'Data generation'

    random.seed(seed)
    samples = torch.Tensor([[random.choices([-1, 1], weights=[1-p, p])[0] for j in range(n)] for i in range(n_samples)])
    targets = torch.prod(samples[:, :k], dim=1) # parity hidden in first k bits

    return samples, targets

def parity(n, k, n_samples, seed=42):
    'Data generation'

    random.seed(seed)
    samples = torch.Tensor([[random.choice([-1, 1]) for j in range(n)] for i in range(n_samples)])
    targets = torch.prod(samples[:, :k], dim=1) # parity hidden in first k bits

    return samples, targets

def staircase_to_parity(n, k, n_samples, stage=2, curriculum_type='left', seed=42):
    'Data generation'

    random.seed(seed)
    samples = torch.Tensor([[random.choice([-1, 1]) for j in range(n)] for i in range(n_samples)])
    targets = torch.prod(samples[:, :k], dim=1)
    if curriculum_type == 'left': 
        for j in range(stage, k):
            targets += torch.prod(samples[:, :j], dim=1)
    elif curriculum_type == 'right':
        for j in range(1, k - stage + 1):
            targets += torch.prod(samples[:, :j], dim=1)
    elif curriculum_type == 'none':
        pass

    return samples, targets

def sample_cn_inputs_sum_biased(seq_length: int,
                                n: int,
                                n_samples: int = 1,
                                p: float = 0.0,
                                seed: int | None = None) -> torch.LongTensor:
    """
    Draw inputs for a C_n automaton with a bias towards higher or lower sums. We sample each symbol from
    Bin(n-1, p).

    Parameters
    ----------
    p : float in [0,1]
    """
    if seed is not None:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    draws = np.random.binomial(n - 1, p, size=(n_samples, seq_length))
    return torch.tensor(draws, dtype=torch.long)

def _lehmer_rank(perm: list[int]) -> int:
    """Encode a permutation as an integer in [0,n!-1] via Lehmer code."""
    n = len(perm)
    rank = 0
    factorial = math.factorial
    for i in range(n):
        c = sum(perm[i] > perm[j] for j in range(i + 1, n))
        rank += c * math.factorial(n - i - 1)
    return rank

def sample_biased_01_inputs(seq_length: int,
                              n_samples: int = 1,
                              p: float = 0.5,
                              seed: int | None = None) -> torch.LongTensor:
    """
    Draw biased Bernoulli samples.

    Parameters
    ----------
    seq_length : int
        Length of the input sequences.
    n_samples : int
        Number of samples to draw.
    p : float
        Probability of drawing 1 (default: 0.5).
    seed : int | None
        Random seed for reproducibility (default: None).

    Returns
    -------
    torch.LongTensor
        Tensor of shape (n_samples, seq_length) containing the drawn inputs.
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    probs = [1-p, p]
    draws = np.random.choice([0, 1], size=(n_samples, seq_length), p=probs)
    return torch.tensor(draws, dtype=torch.long)

def sample_cn_inputs(seq_length: int,
                     n: int,
                     n_samples: int = 1,
                     tv_frac: float = 0.0,
                     preferred: int | None = None,
                     seed: int | None = None,
                     min_prob: float = 0.0) -> torch.LongTensor:
    """
    Draw inputs for a C_n automaton with a dimension-free knob in [0,1].

    Parameters
    ----------
    tv_frac : float in [0,1]
        0 ⇒ exact uniform, 1 ⇒ point mass on `preferred`.
    min_prob : float in [0,1/n]
        Optional lower bound on the probability of every symbol.
        If tv_frac would violate this, it is reduced automatically.
    """
    max_tv  = 1.0 - 1.0/n
    tv      = max_tv * max(0.0, min(tv_frac, 1.0))

    # enforce minimum‑probability constraint if requested
    if min_prob > 0:
        alpha_cap = 1 - n * min_prob
        tv_cap    = alpha_cap * max_tv
        tv        = min(tv, tv_cap)

    if seed is not None:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    if preferred is None:
        preferred = random.randrange(n)

    alpha   = tv / max_tv
    probs   = np.full(n, (1 - alpha) / n)
    probs[preferred] = alpha + (1 - alpha) / n

    draws = np.random.choice(np.arange(n),
                             size=(n_samples, seq_length),
                             p=probs)
    return torch.tensor(draws, dtype=torch.long)

def cot_full_cycle_connectivity(
    cycle_size: int,
    n_samples: int = 1,
    stage: int = 1,
    curriculum_type: str = "none",
    seed: int | None = 42,
    clockwise: bool = True
) -> torch.LongTensor:
    """
    Chain-of-thought data for the connectivity-cycle task (two classes: one graph with two cycles of size n or one graph of a cycle of size 2n).

    Each sample concatenates four pieces:
      1) Graph description tokens.
      2) Query nodes: source, destination.
        3) DFS trace: a deterministic walk from the source around its cycle until returning to the source, with nodes offset by
            +input_vocab_size (= 2 + 2*cycle_size) so they do not collide with input tokens.
        4) Connectivity label: label_offset + b, where label_offset = input_vocab_size + 2*cycle_size + 2 and b ∈ {0, 1},
            appended after the trace.

    If the destination node lies on the same cycle as the source, the label is 1; otherwise 0.
    """
    if cycle_size < 3:
        raise ValueError("cycle_size must be at least 3 to form a simple cycle")

    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    cnxn_id = 0
    sep_id = 1
    question_id = 2
    total_nodes = 2 * cycle_size

    # Token ids:
    #   0 => connection token
    #   1 => separator between edges
    #   2 => question token (between source and destination nodes)
    #   3..(2*cycle_size+2) => node ids
    graph_tokens = list(range(3, 2 * cycle_size + 3))

    # Offsets to keep trace/label distinct from inputs.
    input_vocab_size = total_nodes
    state_offset = input_vocab_size
    label_offset = input_vocab_size + total_nodes + 3

    samples: list[torch.Tensor] = []
    for _ in range(n_samples):
        # Draw a permutation of the 2n nodes
        perm = list(np.random.permutation(graph_tokens))

        # flip a coin to decide between Class A and B
        if random.random() < 0.5:
            # Class A: two disjoint cycles of size n
            # print("Class A: two disjoint cycles")

            cycle_a = perm[:cycle_size]
            cycle_b = perm[cycle_size:]

            # print("Cycle A nodes:", cycle_a)
            # print("Cycle B nodes:", cycle_b)

            edges_a = [(cycle_a[i], cycle_a[(i + 1) % cycle_size]) for i in range(cycle_size)]
            edges_b = [(cycle_b[i], cycle_b[(i + 1) % cycle_size]) for i in range(cycle_size)]
            edges = edges_a + edges_b

            def same_cycle(u: int, v: int) -> bool:
                return (u in cycle_a and v in cycle_a) or (u in cycle_b and v in cycle_b)

            def get_cycle(u: int) -> list[int]:
                return cycle_a if u in cycle_a else cycle_b
            
            # source node must be in cycle_a
            src_node = random.choice(cycle_a)
            # destination node must be in cycle_b
            dest_node = random.choice(cycle_b)
        else:
            # Class B: one cycle of size 2n
            # print("Class B: single cycle")
            cycle_all = perm
            # print("Cycle nodes:", cycle_all)
            edges = [(cycle_all[i], cycle_all[(i + 1) % total_nodes]) for i in range(total_nodes)]

            def same_cycle(u: int, v: int) -> bool:
                return True

            def get_cycle(u: int) -> list[int]:
                return cycle_all
            
            # choose source randomly
            src_node = random.choice(graph_tokens)
            # choose destination at distance cyle_size away
            src_idx = cycle_all.index(src_node)
            dest_idx = (src_idx + cycle_size) % total_nodes
            dest_node = cycle_all[dest_idx]
        
        # print("Source node:", src_node)
        # print("Destination node:", dest_node)

        edges = list(np.random.permutation(edges))

        # Graph description tokens
        graph_desc: list[int] = []
        for idx, (u, v) in enumerate(edges):
            graph_desc.extend([u, cnxn_id, v])
            if idx < len(edges) - 1:
                graph_desc.append(sep_id)
        
        # print('Graph description tokens (transformer input):', graph_desc)

        # Deterministic DFS order: walk clockwise or counter-clockwise once around the source cycle.
        cycle = get_cycle(src_node)
        src_idx = cycle.index(src_node)
        step = 1 if clockwise else -1
        path_nodes = []
        for k in range(len(cycle) + 1):  # include the return to source
            idx = (src_idx + k * step) % len(cycle)
            path_nodes.append(cycle[idx] + state_offset)
            if cycle[idx] == dest_node:
                # for class B, we stop early once we reach the dest_node to have same cot length as class A
                break
        path_tokens = torch.tensor(path_nodes, dtype=torch.long)

        # print('DFS trace tokens (chain of thought):', path_tokens.tolist())

        # Optional curriculum on the DFS trace.
        if curriculum_type == 'none':
            # remove chain of thought
            path_tokens = torch.tensor([], dtype=torch.long)
        elif curriculum_type == 'left':
            keep_start = min(max(stage - 1, 0), path_tokens.size(0) - 1)
            path_tokens = path_tokens[keep_start:]
        elif curriculum_type == 'right':
            if stage <= path_tokens.size(0):
                # remove the last `stage` tokens (for the first stage, remove nothing)
                # subset = path_tokens[:-stage]
                # final_step = path_tokens[-1:].clone()
                # path_tokens = torch.cat([subset, final_step], dim=0)
                path_tokens = path_tokens[:-(stage-1)] if stage > 1 else path_tokens
            else:
                path_tokens = path_tokens[-1:].clone()
        else:
            raise ValueError(f"Unknown curriculum_type={curriculum_type}")

        label_token = label_offset + int(same_cycle(src_node, dest_node))

        # print('Connectivity label token:', label_token)

        sample = torch.cat([
            torch.tensor(graph_desc, dtype=torch.long),
            torch.tensor([src_node, question_id, dest_node], dtype=torch.long),
            path_tokens,
            torch.tensor([label_token], dtype=torch.long),
        ], dim=0)

        samples.append(sample)

    data = torch.stack(samples, dim=0)
    # print('Final sample tokens:', data.tolist())
    return data

def cot_full_Sn(
    seq_length: int,
    n: int,
    n_samples: int = 1,
    stage: int = 1,
    curriculum_type: str = "none",
    p: float = 0.,
    remove_order=None,
    seed: Optional[int] = 42,
) -> torch.LongTensor:
    """
    Autoregressive data for the symmetric group S_n with four generators:
        0 : identity
        1 : n-cycle  
        2 : swap     τ = (01)
        3 : swap     τ = (12)        

    Output shape: (n_samples, seq_length + K + 1)
      first  seq_length columns : input tokens (0, 1, 2, 3)
      next   K + 1 columns          : states encoded as Lehmer ranks, offset by 4
    """
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    # 1. inputs ---------------------------------------------------------\
    if seed is not None:
        inputs = sample_cn_inputs(seq_length=seq_length,
                            n=4,
                            n_samples=n_samples,
                            tv_frac=p,
                            preferred=None,
                            seed=seed)
    else:
        inputs = sample_cn_inputs(seq_length=seq_length,
                            n=4,
                            n_samples=n_samples,
                            tv_frac=p,
                            preferred=None)


    # 2. state updates --------------------------------------------------
    states = torch.zeros(n_samples, seq_length, dtype=torch.long)

    for i in range(n_samples):
        perm = list(range(n))  # identity permutation
        for t in range(seq_length):
            tok = inputs[i, t].item()
            if tok == 0:  # apply identity
                pass
            elif tok == 1:  # apply n‑cycle σ
                # shift left: (0 1 2 … n−1)
                perm = perm[1:] + perm[:1]
            elif tok == 2:         # apply transposition τ = (0 1)
                perm[0], perm[1] = perm[1], perm[0]
            elif tok == 3:         # apply transposition τ = (1 2)
                perm[1], perm[2] = perm[2], perm[1]

            states[i, t] = _lehmer_rank(perm)

    # offset states to avoid collision with input tokens {0,1,2,3}
    states += 4

    # 3. curriculum -----------------------------------------------------
    if curriculum_type == "none":
        states = states[:, -1:]
    elif curriculum_type == "left":
        keep_start = min(max(stage - 1, 0), seq_length - 1)
        states = states[:, keep_start:]
    elif curriculum_type == "right":
        if stage <= seq_length:
            subset = states[:, :-stage]
            final_state = states[:, -1:].clone()
            states = torch.cat([subset, final_state], dim=1)
        else:
            states = states[:, -1:].clone()
    elif curriculum_type == "random_order":
        # Remove the first (stage - 1) tokens from positions defined by remove_order.
        for i in range(stage-1):
            if remove_order[i] < states.shape[1]:
                states[:, remove_order[i]] = -1
        # Remove the -1 tokens from the tensor.
        states = states[states != -1].view(n_samples, -1)
    elif curriculum_type == 'even':
        states = states[:, 2**(stage-1)-1::2**(stage-1)]
    elif curriculum_type == 'linear_composition':
        stage = min(stage, seq_length)
        states = states[:, stage-1::stage]
    else:
        raise ValueError(f"Unknown curriculum_type={curriculum_type}")

    # 4. concatenate (together with starting state)
    start_state = torch.full((n_samples, 1), 4, dtype=torch.long)  # starting state is identity mapped to 4
    data = torch.cat([inputs, start_state, states], dim=1)
    return data

def cot_full_Cn(seq_length, n, n_samples=1, 
                stage=1, curriculum_type='none',
                p=0.5, remove_order=None, seed=42, padded_input=False): 
    """
    Generates data from a Cn automaton that sums input symbols (mod n) sequentially.
    
    For each sample:
      - The first `seq_length` tokens are the input symbols in {0, 1, ..., n-1}.
      - The next tokens are intermediate states (partial sums mod n) after each symbol.
      - Depending on the curriculum_type:
          * 'none': keep only the final state.
          * 'left': remove the first (stage-1) intermediate states, keep the rest.
          * 'right': remove the last (stage-1) intermediate states, keep the final one.
    
    Args:
        seq_length (int): Number of input symbols per sample.
        n (int): Size of the cyclic group Cn. 
        n_samples (int): Number of samples to generate.
        stage (int): For 'left' or 'right' curricula, determines how many states to skip.
        curriculum_type (str): 'none', 'left', 'right'.
        p (float): Bias of input distribution.
        seed (int or None): Random seed for reproducibility. Set to None to get fresh data every call.
    
    Returns:
        Tensor of shape (n_samples, seq_length + K + 1) 
        where K is the number of states you keep (at least 1: the final state).
        Each row: [x_0, x_1, ..., x_{seq_length-1}, s_0, s_1, ..., s_K]
          - x_i in [0, n-1]
          - s_j in [n, 2n-1] are states
    """
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

    # Step 1: Generate random input symbols
    #   shape = (n_samples, seq_length), each entry in [0, n-1]
    # inputs = []
    # for _ in range(n_samples):
    #     row = [random.randint(0, n-1) for _ in range(seq_length)]
    #     inputs.append(row)
    # inputs = torch.tensor(inputs, dtype=torch.long)
    if seed is not None:
        if n == 2:
            # just bias the probability of 0 vs 1
            inputs = sample_biased_01_inputs(seq_length=seq_length,
                                        n_samples=n_samples,
                                        p=p,
                                        seed=seed)
        elif p == 0.:
            inputs = sample_cn_inputs(seq_length=seq_length,
                                n=n,
                                n_samples=n_samples,
                                tv_frac=p,
                                preferred=None,
                                seed=seed)
        else:
            inputs = sample_cn_inputs_sum_biased(seq_length=seq_length,
                                        n=n,
                                        n_samples=n_samples,
                                        p=p,
                                        seed=seed)
    else:
        if n == 2:
            # just bias the probability of 0 vs 1
            inputs = sample_biased_01_inputs(seq_length=seq_length,
                                        n_samples=n_samples,
                                        p=p)
        elif p == 0.:
            inputs = sample_cn_inputs(seq_length=seq_length,
                                n=n,
                                n_samples=n_samples,
                                tv_frac=p,
                                preferred=None)
        else:
            inputs = sample_cn_inputs_sum_biased(seq_length=seq_length,
                                        n=n,
                                        n_samples=n_samples,
                                        p=p)

    # Step 2: Compute partial sums (states)
    #   states[i, t] is the state after reading inputs[i, :t+1].
    #   We'll store the entire path of states, from t=0 to t=seq_length-1,
    #   so shape (n_samples, seq_length).
    states = torch.zeros(n_samples, seq_length, dtype=torch.long)
    for i in range(n_samples):
        curr_state = 0
        for t in range(seq_length):
            x = inputs[i, t].item()
            curr_state = (curr_state + x) % n
            states[i, t] = curr_state

    # map states to dinstinct values
    states = states + n

    # By default, we’d produce all states. Let’s call that full_states = states
    # Then we apply the chosen curriculum.
    if curriculum_type == 'none':
        if not padded_input:
            # Keep only the final state for each row.
            # shape => (n_samples, 1)
            states = states[:, -1:].clone()
        else:
            # Padded input: replace all but final state with a special token -1
            states[:, :-1] = -1
    elif curriculum_type == 'left':
        # Remove the first (stage - 1) states, but keep the rest (including final)
        # We must make sure that the final state is always kept.
        keep_start = min(max(stage - 1, 0), seq_length - 1)
        if not padded_input or (stage == seq_length + 1):
            # Remove the first (stage - 1) states, but keep the rest (including final)
            states = states[:, keep_start:]
        else:
            states[:, :keep_start] = -1

    elif curriculum_type == 'right':
        # Keep from 0 up to the last (stage - 1) states removed, but must keep final state
        # i.e. keep states[:, : seq_length - (stage-1)], then re-append final
        if not padded_input or (stage == seq_length + 1):
            if stage <= seq_length:
                # keep states up to (seq_length - stage), then keep the final
                # (which is states[:, -1])
                subset = states[:, :-stage]
                final_state = states[:, -1:].clone()  # shape (n_samples, 1)
                # So we basically remove the states in the range [seq_length-(stage-1), seq_length-1),
                # but re-add the last one
                states = torch.cat([subset, final_state], dim=1)
            else:
                # If stage is bigger than seq_length, we only keep final
                states = states[:, -1:].clone()
        else:
            if stage <= seq_length:
                states[:, seq_length - stage:-1] = -1
            else:
                states[:, :-1] = -1
    elif curriculum_type == "random_order":
        # Remove the first (stage - 1) tokens from positions defined by remove_order.
        for i in range(stage-1):
            if remove_order[i] < states.shape[1]:
                states[:, remove_order[i]] = -1
        # Remove the -1 tokens from the tensor.
        states = states[states != -1].view(n_samples, -1)
    elif curriculum_type == 'even':
        # always keep final state
        final_state = states[:, -1:].clone()
        states = states[:, 2**(stage-1)-1::2**(stage-1)]
        states = torch.cat([states, final_state], dim=1)
    elif curriculum_type == 'linear_composition':
        # make sure stage is at most seq_length
        stage = min(stage, seq_length)
        if not padded_input:
            states = states[:, stage-1::stage]
        else:
            masked = torch.ones_like(states) * -1
            masked[:, stage-1::stage] = states[:, stage-1::stage]
            states = masked
    else:
        raise ValueError(f"Unknown curriculum_type={curriculum_type}")

    # Finally, we concatenate the inputs with the (possibly truncated) states and we also include the starting state
    # data = torch.cat([inputs, states], dim=1)  # shape = (n_samples, seq_length + #states_kept)
    start_state = torch.full((n_samples, 1), n, dtype=torch.long)  # starting state is 0 mapped to n
    data = torch.cat([inputs, start_state, states], dim=1)

    return data

def cot_full_gridworld(seq_length: int,
                       n: int,
                       n_samples: int = 1,
                       stage: int = 1,
                       curriculum_type: str = 'none',
                       p: float = 0.5,
                       seed: int | None = 42) -> torch.Tensor:
    """
    Generates data from a 1-D gridworld automaton with hard walls at the ends.

    Parameters
    ----------
    seq_length : int
        Number of input symbols per sample.
    n : int
        Number of states in the line world (≥ 2; state 0 is the left wall,
        state n-1 the right wall).
    n_samples : int, default 1
        How many sequences to generate.
    stage : int, default 1
        As in `cot_full_Cn`: how many intermediate states to skip for
        'left' or 'right' curricula.
    curriculum_type : {'none', 'left', 'right'}, default 'none'
        Which curriculum to apply.
    p : float in [0, 1]
        Probability of moving left.
        If p=0.5, uniform left/right symbols are generated.
    seed : int | None, default 42
        RNG seed.  Pass None for fresh randomness each call.

    Returns
    -------
    torch.Tensor
        Shape (n_samples, seq_length + K), K ≥ 1, dtype long.
        Each row: [inputs …, states …] where
          • inputs ∈ {0,1}   (0 = left, 1 = right)
          • states ∈ {n, …, 2n-1}  (original index + n)
    """
    if n < 2:
        raise ValueError("n must be at least 2 (need distinct left/right walls)")
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    # ---------- step 1: inputs ----------
    # uniform left right symbols
    # inputs = torch.randint(0, 2, (n_samples, seq_length), dtype=torch.long)
    # biased left right symbols
    inputs = torch.empty((n_samples, seq_length), dtype=torch.long)
    for s in range(n_samples):
        for t in range(seq_length):
            if random.random() < p:
                inputs[s, t] = 0
            else:
                inputs[s, t] = 1

    # ---------- step 2: states ----------
    states = torch.empty((n_samples, seq_length), dtype=torch.long)
    for s in range(n_samples):
        curr_state = 0
        for t in range(seq_length):
            move = inputs[s, t].item()
            if move == 0 and curr_state > 0:              # left
                curr_state -= 1
            elif move == 1 and curr_state < n - 1:        # right
                curr_state += 1
            states[s, t] = curr_state + 2                # map states to distinct values

    # ---------- curriculum handling ----------
    if curriculum_type == 'none':
        states = states[:, -1:]                          # keep only final
    elif curriculum_type == 'left':
        keep_start = max(stage - 1, 0)
        states = states[:, keep_start:]
    elif curriculum_type == 'right':
        if stage <= seq_length:
            subset = states[:, :-stage]
            final_state = states[:, -1:].clone()
            states = torch.cat([subset, final_state], dim=1)
        else:
            states = states[:, -1:].clone()
    else:
        raise ValueError(f"Unknown curriculum_type={curriculum_type}")

    # ---------- concatenate ----------
    data = torch.cat([inputs, states], dim=1)
    return data

def cot_sparse_parity(n, k, n_samples, stage=1, curriculum_type='none', seed=None) -> torch.Tensor:
    """
    Generates parity data with chain-of-thought (cot) intermediate tokens.
    
    For each sample:
      - The first n tokens are the base sample (each token is -1 or 1).
      - The next k//2 tokens are intermediate, pairwise products: e.g. x[0]*x[1], x[2]*x[3], ...
      - The final token is the parity (product of the first k tokens).
    
    If curriculum_type is 'left' or 'right', then some intermediate tokens are removed.
    
    When seed is None, fresh random data is produced.
    """
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)
        
    # Generate sample bits: shape [n_samples, n]
    samples = torch.tensor(
        [[random.choice([-1, 1]) for _ in range(n)] for _ in range(n_samples)],
        dtype=torch.float
    )
    # Compute parity as product over the first k bits (per row)
    parity = torch.prod(samples[:, :k], dim=1, keepdim=True)
    
    # Compute intermediate tokens: pairwise products of the first k bits.
    intermediate = []
    for j in range(k // 2):
        prod = (samples[:, 2*j] * samples[:, 2*j+1]).view(-1, 1)
        intermediate.append(prod)
    if intermediate:
        intermediate = torch.cat(intermediate, dim=1)
    else:
        intermediate = torch.empty(n_samples, 0)
        
    if curriculum_type == 'left':
        intermediate = intermediate[:, stage-1:]  # Remove the first `stage` tokens.
    elif curriculum_type == 'right':
        intermediate = intermediate[:, :(k // 2)-stage+1]  # Remove the last `stage` tokens.
    
    # Concatenate sample, intermediate tokens, and parity.
    final_samples = torch.cat((samples, intermediate, parity), dim=1)
    return final_samples

def cot_full_parity(n, n_samples, stage=1, curriculum_type='none', seed=42) -> torch.Tensor:
    # Set seeds for reproducibility if provided.
    if seed is not None:
        random.seed(seed)
        torch.manual_seed(seed)

    # Generate input symbols as a tensor of shape [n_samples, n] with values in {0, 1}
    # (Using random.choice on [0, 1])
    symbols = torch.tensor([[random.choice([0, 1]) for _ in range(n)] for _ in range(n_samples)], dtype=torch.long)

    # Compute state sequence for each sample.
    # The automaton starts in state 0.
    state_sequences = []
    for sample in symbols:
        states = []
        current_state = 0
        for s in sample.tolist():
            # Determine next state based on current state and symbol.
            if s == 1:
                # From state 0: 0 -> 1; from state 1: 1 -> 0.
                current_state = 1 - current_state
            # If s == 0, the state remains unchanged.
            states.append(current_state)
        state_sequences.append(states)

    # Convert the list of state sequences to a tensor: shape [n_samples, n]
    states_tensor = torch.tensor(state_sequences, dtype=torch.long)
    states_tensor = states_tensor + 2

    # Apply curriculum modifications if requested.
    # Remove tokens from the state sequence.
    if curriculum_type == 'left':
        # Remove the first (stage-1) tokens.
        states_tensor = states_tensor[:, stage-1:]
    elif curriculum_type == 'right':
        # Remove the last (stage-1) tokens
        states_tensor = torch.cat([
                states_tensor[:, :-(stage)],  # up to the final stage tokens
                states_tensor[:, -1:]         # re-add the last token
            ], dim=1)
    elif curriculum_type == 'none':
        # For curriculum_type == 'none', only provide the final state.
        states_tensor = states_tensor[:, -1:]
    else:
        raise ValueError(f"Unknown curriculum type: {curriculum_type}")

    # Concatenate the symbols with the (possibly modified) state sequence along dim=1.
    final_samples = torch.cat((symbols, states_tensor), dim=1)
    return final_samples

# ------------------------------------------------------------
# IterableDataset that yields all sliding windows from fresh full sequences
# ------------------------------------------------------------
class FreshSlidingWindowDataset(IterableDataset):
    """
    Each time its iterator is invoked, this dataset:
      1. Generates a fresh full sequence (using cot_parity with n_samples=1).
      2. Yields ALL sliding windows (of length n) along with their one-token shifted targets.
    """
    def __init__(self, n, k=42, stage=1, curriculum_type='none', _type='sparse_parity', p_bias=0.0):
        self.n = n      # Desired window (context) length for the transformer.
        self.k = k
        self.stage = stage
        self.curriculum_type = curriculum_type
        self.type = _type
        self.p_bias = p_bias
    
    def set_stage(self, stage):
        """Set a parameter that will be read inside __iter__."""
        self.stage = stage

    def __iter__(self):
        # In an infinite loop, generate a new full sequence and yield all sliding windows.
        while True:
            # Generate 1 fresh full sequence (n_samples=1).
            if self.type == 'full_parity':
                full_seq = cot_full_parity(self.n, n_samples=1, stage=self.stage, 
                                           curriculum_type=self.curriculum_type, seed=None)
            elif self.type == 'sparse_parity':
                # Use cot_sparse_parity for the sparse parity case.
                full_seq = cot_sparse_parity(self.n, self.k, n_samples=1, stage=self.stage, 
                                    curriculum_type=self.curriculum_type, seed=None)
            # if self.type == "full_C'n'" parse the number of states
            elif self.type.startswith('full_C'):
                states_n = int(self.type[6:])
                full_seq = cot_full_Cn(self.n, states_n, n_samples=1, stage=self.stage, 
                                       curriculum_type=self.curriculum_type, p=self.p_bias, seed=None)
            elif self.type.startswith('grid_world'):
                states_n = int(self.type[10:])
                full_seq = cot_full_gridworld(self.n, states_n, n_samples=1, stage=self.stage, 
                                              curriculum_type=self.curriculum_type, p=self.p_bias + 0.5, seed=None)
            # Remove the batch dimension.
            full_seq = full_seq.squeeze(0)
            # print(full_seq)
            # Remap tokens: (-1, 1) -> (0, 1)
            # full_seq = ((full_seq + 1) // 2).long()
            L = full_seq.size(0)
            # Yield all sliding windows of length n and shifted target by 1.
            for i in range(L - self.n):
                # x is the window [i, ..., i + n - 1]
                x = full_seq[i : i + self.n]
                # y is the next tokens [i+1, ..., i + n]
                y = full_seq[i + 1 : i + self.n + 1].clone()  # clone so we can modify

                # We only want to compute loss on the last token of the window,
                # so we set the rest of the values to -1.
                y[0:-1] = -1

                yield x, y

_MIX_CURRICULA = {
    'mix_left': 'left',
    'mix_right': 'right',
    'mix_linear': 'linear_composition',
}

def is_mixture_curriculum(curr_type: str) -> bool:
    return curr_type in _MIX_CURRICULA

def underlying_curriculum(curr_type: str) -> str:
    return _MIX_CURRICULA[curr_type]

def mixture_stage_range(curr_type: str, T: int, task: str) -> tuple[int, int]:
    """Inclusive (lo, hi) stage range for a mixture, chosen so every drawn stage
    yields a constant-length padded sample (length 2T+2 for full_C* tasks).

    Stage T already represents the "only-final-state-visible" distribution under
    padded_input=True for all three underlying curricula; stage T+1 would collapse
    the sample length, so we exclude it from the mixture.
    """
    underlying = _MIX_CURRICULA[curr_type]
    if not task.startswith('full_C'):
        raise NotImplementedError(
            f"Mixture stage range only defined for full_C* tasks; got '{task}'"
        )
    if underlying in ('left', 'right', 'linear_composition'):
        return 1, T
    raise ValueError(f"Mixture not defined for underlying curriculum '{underlying}'")


class FullContextDataset(IterableDataset):
    def __init__(self, T, k=42, stage=1, curriculum_type='none', _type='sparse_parity', p_bias=0.5, remove_order=None, padded_input=False, batch_size=None, mix_eos_pad=False, hint_length=False, track_stage=False):
        self.T = T     # Desired simulation time.
        self.k = k
        self.stage = stage
        self.curriculum_type = curriculum_type
        self.type = _type
        self.p_bias = p_bias
        self.padded_input = padded_input
        # Only used for unpadded mixtures (mix_eos_pad=False): hold the sampled
        # stage constant for `batch_size` consecutive yields so the DataLoader
        # can collate variable-length samples (each batch is one stage, stage
        # varies across batches).
        self.batch_size = batch_size
        # Per-sample mixture mode: stage drawn per yield, samples right-padded
        # with EOS (and y masked to -1 past the true sequence end) so the batch
        # collates at the fixed max length 2T+1. No length hint visible to the
        # model.
        self.mix_eos_pad = mix_eos_pad
        # Length-hint mode: insert one token at position T+1 (between start_state
        # and the answer block) encoding L = (real state tokens) + 1 (the +1 is
        # for the trailing EOS). Vocab grows by T (one token per L in {2..T+1}).
        # Currently only implemented for full_C* tasks.
        self.hint_length = hint_length
        # When True, __iter__ yields (x, y, stage) so the training loop can
        # tally how many samples were drawn at each mixture stage. Off by
        # default so eval loaders keep yielding 2-tuples.
        self.track_stage = track_stage
        if hint_length and not _type.startswith('full_C'):
            raise NotImplementedError(
                f"hint_length is currently only implemented for full_C* tasks; got '{_type}'"
            )

        if is_mixture_curriculum(curriculum_type):
            self._mix_underlying = underlying_curriculum(curriculum_type)
            self._mix_lo, self._mix_hi = mixture_stage_range(curriculum_type, self.T, self.type)
            if mix_eos_pad:
                if padded_input:
                    raise ValueError(
                        "mix_eos_pad=True requires padded_input=False (sentinel padding "
                        "and EOS padding are mutually exclusive mixture modes)."
                    )
            elif not padded_input and batch_size is None:
                raise ValueError(
                    f"Mixture curriculum '{curriculum_type}' with padded_input=False "
                    "requires batch_size to be passed so a batch can be collated at one stage."
                )
        else:
            if mix_eos_pad:
                raise ValueError("mix_eos_pad=True is only valid for mixture curricula")
            self._mix_underlying = None
            self._mix_lo, self._mix_hi = None, None

        if self.curriculum_type == 'random_order' and remove_order is None:
            # generate a random permutation of the sequence indices
            self.remove_order = [x.item() for x in torch.randperm(self.T-1)]
            print("Permutation:", self.remove_order)
        elif self.curriculum_type == 'random_order':
            self.remove_order = remove_order
        else:
            self.remove_order = None

    def set_stage(self, stage):
        """Set a parameter that will be read inside __iter__.

        For mixture curricula, the stage is sampled per yield, so external
        set_stage calls are ignored.
        """
        if self._mix_underlying is not None:
            return
        self.stage = stage

    def __iter__(self):
        # In an infinite loop, generate a new full sequence and yield all sliding windows.
        # For unpadded mixtures, hold the sampled stage constant for batch_size
        # yields so a batch is one stage (variable across batches).
        batch_stage = None
        in_batch_count = 0
        while True:
            # Resolve effective curriculum/stage for this yield. In mixture mode
            # we draw a stage uniformly from the configured range and dispatch
            # to the underlying single-stage curriculum.
            if self._mix_underlying is not None:
                effective_curr = self._mix_underlying
                if self.padded_input or self.mix_eos_pad:
                    # Sentinel mode and EOS-pad mode both use a constant per-sample
                    # length (sentinels in the CoT block, or EOS to the right), so
                    # stage can vary per yield and batches still collate.
                    effective_stage = random.randint(self._mix_lo, self._mix_hi)
                else:
                    if batch_stage is None or in_batch_count >= self.batch_size:
                        batch_stage = random.randint(self._mix_lo, self._mix_hi)
                        in_batch_count = 0
                    effective_stage = batch_stage
                    in_batch_count += 1
            else:
                effective_curr = self.curriculum_type
                effective_stage = self.stage

            # Generate 1 fresh full sequence (n_samples=1).
            if self.type == 'full_parity':
                full_seq = cot_full_parity(self.T, n_samples=1, stage=effective_stage,
                                           curriculum_type=effective_curr, seed=None)
            elif self.type == 'sparse_parity':
                # Use cot_sparse_parity for the sparse parity case.
                full_seq = cot_sparse_parity(self.T, self.k, n_samples=1, stage=effective_stage,
                                            curriculum_type=effective_curr, seed=None)
            elif self.type.startswith('full_C'):
                states_n = int(self.type[6:])
                full_seq = cot_full_Cn(self.T, states_n, n_samples=1, stage=effective_stage,
                                       curriculum_type=effective_curr, p=self.p_bias, remove_order=self.remove_order, seed=None, padded_input=self.padded_input)
                eos_token = 2*states_n
            elif self.type.startswith('grid_world'):
                states_n = int(self.type[10:])
                full_seq = cot_full_gridworld(self.T, states_n, n_samples=1, stage=effective_stage,
                                              curriculum_type=effective_curr, p=self.p_bias, seed=None)
            elif self.type.startswith('full_S'):
                states_n = int(self.type[6:])
                full_seq = cot_full_Sn(self.T, states_n, n_samples=1, stage=effective_stage,
                                       curriculum_type=effective_curr, p=self.p_bias, remove_order=self.remove_order, seed=None)
                eos_token = math.factorial(states_n) + 4
            elif self.type == 'graph_connectivity':
                full_seq = cot_full_cycle_connectivity(self.T, n_samples=1, stage=effective_stage,
                                                       curriculum_type=effective_curr, seed=None)
                eos_token = 2 * 2 * self.T + 3 + 2  # 2*total_nodes + 3 (seperators) + 2 (label)
            

            # Remove the batch dimension.
            full_seq = full_seq.squeeze(0)

            if self.hint_length:
                # full_seq is currently [inputs(T), start(1), states(K)] where K
                # depends on stage/curriculum (variable in hard removal, T in
                # padded mode with -1 sentinels). L = real_states + 1 (for EOS).
                states_block = full_seq[self.T + 1:]
                real_states = int((states_block != -1).sum().item())
                L = real_states + 1
                # vocab layout for full_C*: [inputs..., start, states..., EOS,
                # (sentinel if padded), hint_2, hint_3, ..., hint_{T+1}].
                hint_base = eos_token + 1 + (1 if self.padded_input else 0)
                hint_tok = hint_base + (L - 2)
                hint_t = torch.tensor([hint_tok], dtype=full_seq.dtype)
                full_seq = torch.cat([full_seq[:self.T + 1], hint_t, full_seq[self.T + 1:]])

            # Append a EOS token at the end
            full_seq = torch.cat([full_seq, torch.tensor([eos_token]).view(-1)])

            x = full_seq[:-1]
            y = full_seq[1:].clone()
            # replace the -1 tokens in x with a padded token (EOS+1)
            x[x == -1] = eos_token + 1

            # mask out the inputs (and the hint position if present)
            input_mask_len = self.T + (1 if self.hint_length else 0)
            if self.type == 'graph_connectivity':
                y[:8*self.T + 1] = -1
            else:
                y[:input_mask_len] = -1

            if self.mix_eos_pad:
                # Right-pad x with EOS and y with -1 to the fixed max length
                # (2T+1 without hint, 2T+2 with hint). The final real target
                # in y is already EOS, so the model still learns when to stop;
                # padded positions contribute no loss.
                target_len = 2 * self.T + 1 + (1 if self.hint_length else 0)
                cur_len = x.size(0)
                if cur_len < target_len:
                    pad_n = target_len - cur_len
                    x = torch.cat([x, torch.full((pad_n,), eos_token, dtype=x.dtype)])
                    y = torch.cat([y, torch.full((pad_n,), -1, dtype=y.dtype)])

            if self.track_stage:
                yield x, y, torch.tensor(effective_stage, dtype=torch.long)
            else:
                yield x, y


# # draw one sample from FullContextDataset for testing
# if __name__ == "__main__":
#     dataset = FullContextDataset(T=10, stage=3, curriculum_type='right', _type='full_C2', padded_input=True)
#     iterator = iter(dataset)
#     x, y = next(iterator)
#     print("x:", x)
#     print("y:", y)

def fourier_coefficients(f, n, inputs=None, device='cpu', max_order=3):
    # Generate all possible inputs in {-1, +1}^n
    # inputs = torch.Tensor([[random.choice([-1, 1]) for j in range(n)] for i in range(min(2**n, 2**15))])
    if inputs is None:
        inputs = torch.Tensor(list(itertools.product([-1, 1], repeat=n)))
    
    # Initialize dictionary to store Fourier coefficients
    coeffs = {}
    
    with torch.no_grad():
        # Precompute the function values
        values = f(inputs.to(device))
        # Loop over all subsets S of {1, ..., n}
        for order in range(max_order + 1):
            for subset in itertools.combinations(range(n), order):
                if subset and subset[0] == 0 and all(subset[i] + 1 == subset[i + 1] for i in range(len(subset) - 1)):
                    # Compute the parity basis function χ_S(x)
                    chi_S = torch.prod(inputs[:, subset], dim=1) # we can compute this more efficiently

                    # Compute the Fourier coefficient
                    coeffs[tuple(subset)] = abs(torch.mean(chi_S.to(device).squeeze_() * values.to(device).squeeze_()).item())
                    break
    
    return coeffs

@torch.no_grad()
def get_sensitivity(predict_fn, inputs, argmax: bool = True):
    """Get sensitivity of predict_fn on inputs.

    Returns normalized value in [0, 1], where 0 means no sensitivity, and 1 means sensitivity of n_features.

    Args:
        predict_fn: Function to evaluate.
        inputs: Boolean tensor of shape [n_samples, n_features]
        argmax: Reduce output of model_fn on the final axis by taking argmax (for logits).
    """
    _, n_features = inputs.size()
    index = torch.arange(n_features)
    n_flipped = 0
    n_total = 0
    for sample in inputs:
        source = predict_fn(sample)
        batch = sample.repeat(n_features, 1)
        batch[index, index] = -batch[index, index]
        neighbors = predict_fn(batch)
        if argmax:
            source = source.sign()
            neighbors = neighbors.sign()
        n_flipped += (neighbors != source).sum().item()
        n_total += len(neighbors)
    return n_flipped / n_total

def sensitivity_calc(data, model, mask_idx, device='cuda', args=None):
    model.eval()

    if (mask_idx is not None):
        # create mask
        idx = torch.LongTensor([mask_idx for _ in range(data.shape[1])])
        mask = torch.zeros(data.shape[1], args.width)
        mask.scatter_(1, idx, 1.)

        predict_fn = lambda x: model.masked_forward(x, mask.to(device))
    else:
        predict_fn = lambda x: model(x)

    return args.n * get_sensitivity(predict_fn, data.to(device))

def mean_and_std_across_seeds(list_stats):
    array_stats = np.array(list_stats)
    mean = np.average(array_stats, axis=0)
    std =  np.std(array_stats, axis=0)

    return mean, std

def acc_calc(dataloader, model, mask_idx=None, device='cpu', args=None, faithfulness=False):
    model.eval()

    acc, total = 0, 0
    for id, (x_batch, y_batch) in enumerate(dataloader):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)
        if (mask_idx is not None):
            # create mask
            idx = torch.LongTensor([mask_idx for _ in range(len(y_batch))])
            mask = torch.zeros(len(y_batch), args.width)
            mask.scatter_(1, idx, 1.)

            pred = model.masked_forward(x_batch, mask.to(device))
            if (faithfulness):
                fullmodel_pred = model(x_batch)
        else:
            pred = model(x_batch)
        if (faithfulness):
            acc += (torch.sign(torch.squeeze(pred)) == torch.sign(torch.squeeze(fullmodel_pred))).sum().item()    
        else:
            acc += (torch.sign(torch.squeeze(pred)) == y_batch).sum().item()
        total += x_batch.shape[0]
    
    return acc / total

def loss_calc(dataloader, model, loss_fn, device='cuda'):
    model.eval()

    loss, total = 0, 0
    for id, (x_batch, y_batch) in enumerate(dataloader):
        x_batch, y_batch = x_batch.to(device), y_batch.to(device)

        pred = model(x_batch)
        loss += loss_fn(pred, y_batch).sum().item()
        total += x_batch.shape[0]

    return loss / total

def circuit_discovery_linear(epoch, saved_model, norms, dataloader, device='cuda', args=None):
    # Calculate least number of neurons that recovers original (train set) performance with linear search

    values = np.array(norms['feats'][epoch]).argsort()
    for k in range(1, args.width):
        idx = values[-k:]
        masked_acc = acc_calc(dataloader, saved_model, idx, device=device, args=args)
        full_acc = acc_calc(dataloader, saved_model, device=device, args=args)

        if (masked_acc == full_acc):
            return k, idx
    
    return float('inf'), None # mistake
    
def circuit_discovery_binary(epoch, saved_model, norms, dataloader, device='cuda', args=None):
    # Calculate least number of neurons that recovers original (train set) performance with binary search (assuming that it increases monotonically)
    
    left, right = 1, args.width
    prev_k = -1
    min_k, min_idx = float('inf'), None

    values = np.array(norms['feats'][epoch]).argsort()
    while left < right:
        k = (left + right) // 2
        if (prev_k == k):
            break

        idx = values[-k:]
        masked_acc = acc_calc(dataloader, saved_model, idx, device=device, args=args)
        full_acc = acc_calc(dataloader, saved_model, device=device, args=args)

        if (masked_acc == full_acc) and (k < min_k):
            min_k = k
            min_idx = idx
        if (masked_acc < full_acc):
            left = k
        else:
            right = k + 1

        prev_k = k
    
    return min_k, min_idx

# -------------------------------
# Custom Transformer Encoder Layer
# -------------------------------
class CustomTransformerEncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_feedforward=128, dropout=0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        # # Extra MLP inserted immediately after the self-attention sublayer
        # self.extra_mlp = nn.Sequential(
        #     nn.Linear(d_model, d_model),
        #     nn.ReLU(),
        #     nn.Linear(d_model, d_model)
        # )
        # Standard feed-forward network
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        
        # Three LayerNorms to normalize after each sublayer
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropouts for residual connections
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(self, src, src_mask=None, src_key_padding_mask=None):
        # Self-attention sublayer
        attn_output, _ = self.self_attn(src, src, src, attn_mask=src_mask,
                                          key_padding_mask=src_key_padding_mask)
        src = src + self.dropout1(attn_output)
        src = self.norm1(src)
        
        # # Extra MLP after attention
        # extra_output = self.extra_mlp(src)
        # src = src + self.dropout3(extra_output)
        # src = self.norm2(src)
        
        # Standard feed-forward sublayer
        ff_output = self.linear2(self.dropout(torch.relu(self.linear1(src))))
        src = src + self.dropout2(ff_output)
        src = self.norm3(src)
        return src

# -------------------------------
# Transformer model definition using the custom layer
# -------------------------------
class TransformerModel(nn.Module):
    def __init__(self, n, T, transformer_layers, num_heads=1, dim_feedforward=128, dropout=0.1):
        """
        Here we fix d_model = seq_len = n + T in order to use one-hot positional embeddings.
        """
        super().__init__()
        self.n = n
        self.T = T
        self.seq_len = n + T  # total sequence length
        self.d_model = self.seq_len  # Enforce d_model = sequence length
        
        # Token embedding: map {-1, 1} to indices {0, 1}.
        self.token_embedding = nn.Embedding(2, self.d_model)
        
        # Fixed one-hot positional embeddings.
        self.positional_embedding = nn.Embedding(self.seq_len, self.d_model)
        self.positional_embedding.weight.data = torch.eye(self.seq_len)
        self.positional_embedding.weight.requires_grad = False
        
        # Stack of custom transformer layers.
        self.layers = nn.ModuleList([
            CustomTransformerEncoderLayer(self.d_model, num_heads, dim_feedforward, dropout)
            for _ in range(transformer_layers)
        ])
        
        # Output linear layer to produce a scalar prediction per token.
        self.output_linear = nn.Linear(self.d_model, 1)
    
    def forward(self, x):
        """
        x: Tensor of shape (batch, seq_length) with values -1 or 1.
        """
        batch_size, seq_length = x.size()
        positions = torch.arange(seq_length, device=x.device).unsqueeze(0).expand(batch_size, seq_length)
        token_indices = ((x + 1) // 2).long()  # Convert {-1,1} to {0,1}
        token_emb = self.token_embedding(token_indices)  # (batch, seq_length, d_model)
        pos_emb = self.positional_embedding(positions)     # (batch, seq_length, d_model)
        x_emb = token_emb + pos_emb
        
        # Transformer expects (seq_length, batch, d_model)
        x_emb = x_emb.transpose(0, 1)
        
        # Create a causal mask to prevent attending to future tokens.
        mask = torch.triu(torch.ones(seq_length, seq_length, device=x.device) * float('-inf'), diagonal=1)
        
        # Pass through the custom transformer layers.
        for layer in self.layers:
            x_emb = layer(x_emb, src_mask=mask)
        
        x_emb = x_emb.transpose(0, 1)  # (batch, seq_length, d_model)
        output = self.output_linear(x_emb)  # (batch, seq_length, 1)
        output = output.squeeze(-1)         # (batch, seq_length)
        return output

def generate_transformer(model, sample, T):
    """
    Given an initial sample (batch, n), autoregressively generate T tokens.
    The model expects an input sequence (batch, current_length) and returns predictions.
    """
    generated = sample
    for _ in range(T):
        # Feed the current sequence into the transformer.
        output = model(generated)
        # Get the prediction for the last token.
        # Since the output is continuous, we use sign to decide the token (-1 or 1).
        last_pred = output[:, -1]
        next_token = torch.where(last_pred >= 0, torch.tensor(1.0, device=last_pred.device), torch.tensor(-1.0, device=last_pred.device)).unsqueeze(1)
        generated = torch.cat([generated, next_token], dim=1)
    return generated

class Iterated_MLP(torch.nn.Module):
    def __init__(self, input_dim=40, base_width=1000, generation_length=3):
        super(Iterated_MLP, self).__init__()
        self.d = input_dim
        self.linear1 = torch.nn.Linear(input_dim, base_width)
        self.activation = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(base_width, 1, bias=False)
        self.generation_length = generation_length
    
    def forward(self, x):
        for t in range(self.generation_length):
            # Run the last d bits through the model.
            current_input = x[:, -self.d:]
            out = self.linear1(current_input)
            out = self.activation(out)
            out = self.linear2(out)  # shape: (batch_size, 1)
            x = torch.cat((x, out), dim=1)
        return x

class FF1(torch.nn.Module):
    def __init__(self, input_dim=40, width=1000):
        super(FF1, self).__init__()
        self.linear1 = torch.nn.Linear(input_dim, width)
        self.activation = torch.nn.ReLU()
        self.linear2 = torch.nn.Linear(width, 1, bias=False)

    def forward(self, x):
        x = self.linear1(x)
        x = self.activation(x)
        x = self.linear2(x)
        return x

    def masked_forward(self, x, mask):
        x = self.linear1(x)
        x = self.activation(x)
        x = x * mask
        x = self.linear2(x)
        return x

class MyHingeLoss(torch.nn.Module):
    def __init__(self):
        super(MyHingeLoss, self).__init__()

    def forward(self, output, target):
        hinge_loss = 1 - torch.mul(torch.squeeze(output), torch.squeeze(target))
        hinge_loss[hinge_loss < 0] = 0
        return hinge_loss

class ArityFinder:
    def __init__(self, model, inputs):
        self.model = model
        self.inputs = inputs
        self.predictions = self.predict()

    def predict(self):
        return self.model(self.inputs).sign()
    
    @torch.no_grad()
    def get_active_inputs(self, key: str = "linear1") -> list:
        self.linear = self.model.get_submodule(key)
        arange = torch.arange(self.linear.weight.size(1)).to('cuda')
        all_active = []
        for neuron, weights in enumerate(self.linear.weight):
            self.neuron = neuron
            self.old_weights = weights.data.clone()
            self.indices = weights.abs().argsort()
            n_pruned = self.get_n_pruned(0, len(weights))
            active = arange[self.indices >= n_pruned]
            all_active.append(active.tolist())

        return all_active

    @torch.no_grad()
    def get_arities(self, key: str = "linear1") -> list:
        self.linear = self.model.get_submodule(key)
        arities = []
        for neuron, weights in enumerate(self.linear.weight):
            self.neuron = neuron
            self.old_weights = weights.data.clone()
            self.indices = weights.abs().argsort()
            n_pruned = self.get_n_pruned(0, len(weights))
            arities.append(len(weights) - n_pruned)
        return arities

    def get_n_pruned(self, floor, ceil) -> int:
        """Get the arity of self.neuron.

        Args:
            floor: Number we know we can prune.
            ceil: Number we could possibly prune.
        
        # TODO: Could possibly simplify base case.
        """
        if floor == ceil:
            return floor

        midpoint = (floor + ceil + 1) // 2
        mask = (self.indices >= midpoint)
        self.linear.weight.data[self.neuron] *= mask
        predictions = self.predict()
        self.linear.weight.data[self.neuron] = self.old_weights
        if (predictions == self.predictions).all():
            return self.get_n_pruned(midpoint, ceil)
        else:
            return self.get_n_pruned(floor, midpoint - 1)