import torch
from torch.functional import F
from transformers import GPT2Config, GPTNeoXConfig, GPT2LMHeadModel, GPTNeoXForCausalLM
import numpy as np
import math

def get_model(args):
    if args.model_type == 'gpt2':
        TFModel = GPT2LMHeadModel
    elif args.model_type == 'gpt_neox':
        TFModel = GPTNeoXForCausalLM
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    # if mlp_width is None, set it to d_embd * 4
    if args.mpl_width is None:
        args.mpl_width = args.d_embd * 4
    if args.task.startswith('full_C'):
        states_n = int(args.task[6:])
        if args.curr_type == 'none':
            # if no curriculum, context length equal to T+1
            context_len = args.T+1
        else:
            # if curriculum, context length equal to 2*T
            context_len = 2 * args.T
        
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=2*states_n+1,    # Add 1 for the EOS token
                n_positions=context_len,   # Transformer sees sequences of length T or 2*T
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                eos_token_id=2*states_n,
                seed=args.seed
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=2*states_n+1,
                hidden_size=args.d_embd,
                num_hidden_layers=args.depth,
                num_attention_heads=args.n_heads,
                intermediate_size=args.mpl_width,
                max_position_embeddings=context_len,
                hidden_act="gelu",
                layer_norm_eps=1e-5,
                rotary_pct=1.0,
                rotary_emb_base=10000.0,
                eos_token_id=2*states_n,
                tie_word_embeddings=False,
                use_cache=True
            )
    elif args.task == 'full_parity':
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=4,    # Tokens: 0 and 1
                n_positions=2*args.T,   # Transformer sees sequences of length 2*T
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                seed=args.seed
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=4,
                hidden_size=args.d_embd,
                num_hidden_layers=args.depth,
                num_attention_heads=args.n_heads,
                intermediate_size=args.mpl_width,
                max_position_embeddings=2*args.T,
                hidden_act="gelu",
                layer_norm_eps=1e-5,
                rotary_pct=1.0,
                rotary_emb_base=10000.0,
                tie_word_embeddings=False,
                use_cache=True
            )
    elif args.task.startswith('grid_world'):
        states_n = int(args.task[10:])
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=states_n+2,   
                n_positions=2*args.T,   # Transformer sees sequences of length 2*T
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                seed=args.seed
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=states_n+2,
                hidden_size=args.d_embd,
                num_hidden_layers=args.depth,
                num_attention_heads=args.n_heads,
                intermediate_size=args.mpl_width,
                max_position_embeddings=2*args.T,
                hidden_act="gelu",
                layer_norm_eps=1e-5,
                rotary_pct=1.0,
                rotary_emb_base=10000.0,
                tie_word_embeddings=False,
                use_cache=True
            )
    elif args.task.startswith('full_S'):
        perm_n = int(args.task[6:])
        # number of states equal to perm_n factorial
        states_n = math.factorial(perm_n)
        if args.curr_type == 'none':
            # if no curriculum, context length equal to T
            context_len = args.T+1
        else:
            # if curriculum, context length equal to 2*T
            context_len = 2 * args.T
        
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=states_n+5,   # 4 permutation actions: 0, 1, 2, 3
                n_positions=context_len,   # Transformer sees sequences of length 2*T
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                eos_token_id=states_n+4,
                seed=args.seed
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=states_n+5,
                hidden_size=args.d_embd,
                num_hidden_layers=args.depth,
                num_attention_heads=args.n_heads,
                intermediate_size=args.mpl_width,
                max_position_embeddings=context_len,
                hidden_act="gelu",
                layer_norm_eps=1e-5,
                rotary_pct=1.0,
                rotary_emb_base=10000.0,
                tie_word_embeddings=False,
                eos_token_id=states_n+4,
                use_cache=True
            )

    model = TFModel(model_config)

    return model

def generate(
    model, 
    idx, 
    max_new_tokens, 
    temperature=1.0, 
    do_sample=False, 
    top_k=None,
    return_logprobs=False
):
    """
    Generate sequences until EOS token is encountered.
    
    Args:
        model: The model to use for generation
        idx: Initial token indices
        max_new_tokens: Maximum number of tokens to generate
        temperature: Temperature for sampling
        do_sample: Whether to sample or take most likely token
        top_k: If not None, use top-k filtering
        return_logprobs: If True, also return log probabilities

    Returns:
        If return_logprobs=False:
            torch.Tensor: Generated token indices
        If return_logprobs=True:
            tuple: (generated token indices, log probabilities of sampled tokens)
    """
    # Track which sequences are still active (haven't generated EOS)
    batch_size = idx.size(0)
    active = torch.ones(batch_size, dtype=torch.bool, device=idx.device)
    eos_token = model.config.eos_token_id
    
    # Store statistics if requested
    if return_logprobs:
        # For log probs of selected tokens
        log_probs_list = []
    
    for _ in range(max_new_tokens):
        # Process only active sequences
        active_indices = torch.nonzero(active, as_tuple=True)[0]
        if len(active_indices) == 0:
            break  # All sequences have completed

        # Extract active sequences
        idx_active = idx.index_select(0, active_indices)
        
        # # Crop if needed
        if model.config.model_type == 'gpt2':
            if idx_active.size(1) > model.config.n_positions:
                idx_cond = idx_active[:, -model.config.n_positions:]
            else:
                idx_cond = idx_active
        elif model.config.model_type in ['mistral', 'gpt_neox']:
            if idx_active.size(1) > model.config.max_position_embeddings:
                idx_cond = idx_active[:, -model.config.max_position_embeddings:]
            else:
                idx_cond = idx_active
        else:
            raise ValueError(f"Unknown model type: {model.config.model_type}")

        # Forward pass
        output = model(input_ids=idx_cond)
        logits = output.logits[:, -1, :] / temperature  # Shape: [active_batch_size, vocab_size]

        # Apply top_k
        if top_k is not None:
            v, _ = torch.topk(logits, top_k)
            logits[logits < v[:, [-1]]] = -float('Inf')

        # Sample or take top
        probs = F.softmax(logits, dim=-1)
        if do_sample:
            idx_next = torch.multinomial(probs, num_samples=1)
        else:
            _, idx_next = torch.topk(probs, k=1, dim=-1)
            
        # If returning stats, store log probs and logits
        if return_logprobs:
            # Create a tensor of zeros to hold log probs for all sequences in batch
            batch_log_probs = torch.zeros(batch_size, 1, device=idx.device)
            
            # For active sequences, compute log probability of selected token
            log_probs = F.log_softmax(logits, dim=-1)
            batch_indices = torch.arange(len(active_indices), device=idx.device)
            token_log_probs = log_probs[batch_indices, idx_next.squeeze(-1)]
            
            # Store the log probs for active sequences
            batch_log_probs[active_indices] = token_log_probs.unsqueeze(-1)
            log_probs_list.append(batch_log_probs)

        # Check for EOS in new tokens
        eos_mask = (idx_next.squeeze(-1) == eos_token)
        
        # Update active status for parent indices
        active[active_indices[eos_mask]] = False

        # Create new sequences with generated tokens
        new_idx = torch.zeros((batch_size, idx.size(1) + 1), dtype=idx.dtype, device=idx.device)
        new_idx.fill_(eos_token)  # Fill with padding (EOS) by default
        new_idx[:, :-1] = idx     # Copy existing tokens
        new_idx[active_indices, -1] = idx_next.squeeze(-1)  # Add new tokens only for active sequences
        idx = new_idx

    if return_logprobs:
        # Stack all collected statistics
        if log_probs_list:
            all_log_probs = torch.cat(log_probs_list, dim=1)  # Shape: [batch_size, seq_len]
            return idx, all_log_probs
        else:
            # Return empty tensors if no tokens were generated
            empty_log_probs = torch.zeros((batch_size, 0), device=idx.device)
            return idx, empty_log_probs
    else:
        return idx

@torch.no_grad()
def evaluate_model(model, loader, T: int, verbose=False, return_len=False, temperature=1.0, do_sample=False):
    model.eval()
    eos_id = model.config.eos_token_id
    correct, total, lengths = 0, 0, []
    for _ in range(10):
        inputs, targets = next(loader)
        inputs, targets = inputs.to(model.device), targets.to(model.device)
        
        # Generate predictions
        autoregressive_out = generate(model, inputs[:, :T], max_new_tokens=10*T+1,
                                      temperature=temperature, do_sample=do_sample)
        # autoregressive_out = torch.randint_like(targets, high=eos_id+1, low=0)
        # if verbose:
        #     print('predicted sequence', autoregressive_out, 'target sequence', targets)
        
        # Create EOS masks and find first occurrence positions
        pred_mask = autoregressive_out == eos_id
        target_mask = targets == eos_id
        
        # Get first EOS positions (using argmax to find first occurrence)
        pred_positions = torch.argmax(pred_mask.float(), dim=1)
        target_positions = torch.argmax(target_mask.float(), dim=1)
        
        # Create validity masks
        valid_pred = (pred_mask.any(dim=1)) & (pred_positions > 0)
        valid_target = (target_mask.any(dim=1)) & (target_positions > 0)
        valid = valid_pred & valid_target
        
        # Compute safe indices
        pred_prev_indices = torch.clamp(pred_positions - 1, min=0)
        target_prev_indices = torch.clamp(target_positions - 1, min=0)
        if return_len:
            lengths.append(torch.clamp(pred_positions-T, min=0))
        if verbose:
            print('prediction index', pred_prev_indices)
            print('target index', target_prev_indices)
        
        # Gather tokens using advanced indexing
        batch_indices = torch.arange(autoregressive_out.size(0), device=model.device)
        pred = autoregressive_out[batch_indices, pred_prev_indices]
        target = targets[batch_indices, target_prev_indices]
        if verbose:
            print('prediction token', pred, 'target token', target)
        
        # Update counts
        correct += ((pred == target) & valid).sum()
        total += targets.size(0)
    if return_len:
        return correct / total if total > 0 else torch.Tensor([0.0]), torch.cat(lengths, dim=0)
    else:
        return correct / total if total > 0 else torch.Tensor([0.0])