import torch
import torch.nn as nn
from torch.functional import F
from transformers import GPT2Config, GPTNeoXConfig, GPT2LMHeadModel, GPTNeoXForCausalLM
from transformers.activations import NewGELUActivation
from transformers.modeling_outputs import CausalLMOutputWithCrossAttentions
import numpy as np
import math


def get_model(args):
    if args.model_type == 'gpt2':
        TFModel = GPT2LMHeadModel
    elif args.model_type == 'gpt_neox':
        TFModel = GPTNeoXForCausalLM
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")
    if args.padded_input:
        extra_token = 1
    else:
        extra_token = 0
    hint_length = getattr(args, 'hint_length', False)
    # if mlp_width is None, set it to d_embd * 4
    if args.mpl_width is None:
        args.mpl_width = args.d_embd * 4
    if args.task.startswith('full_C'):
        states_n = int(args.task[6:])
        if args.curr_type == 'none' and not args.padded_input and not hint_length:
            # No curriculum AND non-padded AND no hint: sample is [inputs, start, final, EOS]
            # of length T+3, model sees T+2 after the (x, y) shift.
            context_len = args.T+2
        else:
            # Curriculum (or padded): full-length sample [inputs, start, T states, EOS] = 2T+2,
            # model sees 2T+1 after shift. This covers the padded `none` case too.
            # With hint_length=True, +1 for the inserted hint token at position T+1.
            context_len = 2 * args.T + 1 + (1 if hint_length else 0)

        # Vocab layout: [inputs(0..n-1), start(n), states(n+1..2n-1), EOS(2n),
        #                sentinel(2n+1, only if padded_input), hint_2..hint_{T+1} (T tokens, only if hint_length)].
        hint_extra = args.T if hint_length else 0
        vocab_size = 2 * states_n + 1 + extra_token + hint_extra

        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=vocab_size,
                n_positions=context_len,   # Transformer sees sequences of length context_len
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                eos_token_id=2*states_n,
                seed=args.seed,
                # tie_word_embeddings=args.tied_embeddings
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=vocab_size,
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
        if args.curr_type == 'none' and not args.padded_input:
            # No curriculum AND non-padded: short sample of length T+3 -> T+2 after shift.
            context_len = args.T+2
        else:
            # Curriculum (or padded): full-length sample 2T+2 -> 2T+1 after shift.
            context_len = 2 * args.T + 1
        
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=states_n+5+extra_token,   # 4 permutation actions: 0, 1, 2, 3
                n_positions=context_len,   # Transformer sees sequences of length context_len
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
                vocab_size=states_n+5+extra_token,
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
    elif args.task == 'graph_connectivity':
        if args.curr_type == 'none':
            # if no curriculum, context length equal to input+1
            context_len = 8*args.T + 3
        else:
            # if curriculum, context length equal to 9*T + 4
            context_len = 8*args.T + 2 + args.T + 1 + 1  
        if args.model_type == 'gpt2':
            model_config = GPT2Config(
                vocab_size=4*args.T+6+extra_token,    
                n_positions=context_len,   # Transformer sees sequences of length context_len
                n_embd=args.d_embd,   # Model embedding dimension
                n_layer=args.depth,   # Number of transformer blocks
                n_head=args.n_heads,   # Number of attention heads
                n_inner=args.mpl_width,  # Feedforward layer size
                activation_function="gelu_new",
                eos_token_id=4*args.T+5,
                seed=args.seed
            )
        else:  # gpt_neox
            model_config = GPTNeoXConfig(
                vocab_size=4*args.T+6+extra_token,
                hidden_size=args.d_embd,
                num_hidden_layers=args.depth,
                num_attention_heads=args.n_heads,
                intermediate_size=args.mpl_width,
                max_position_embeddings=context_len,
                hidden_act="gelu",
                layer_norm_eps=1e-5,
                rotary_pct=1.0,
                rotary_emb_base=10000.0,
                eos_token_id=4*args.T+5,
                tie_word_embeddings=False,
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
    return_logprobs=False,
    curr='left',
    stage=1,
    padded_token=None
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
        curr: Curriculum type. If input is padded, curriculum type affects where we append special tokens at inference.
        stage: Current stage of the curriculum. Affects how many special tokens to append at inference.
        padded_token: The special token used for padding during generation.
    Returns:
        If return_logprobs=False:
            torch.Tensor: Generated token indices
        If return_logprobs=True:
            tuple: (generated token indices, log probabilities of sampled tokens)
    """
    # Track which sequences are still active (haven't generated EOS)
    batch_size = idx.size(0)
    seq_len = idx.size(1) - 1
    active = torch.ones(batch_size, dtype=torch.bool, device=idx.device)
    eos_token = model.config.eos_token_id
    
    # Store statistics if requested
    if return_logprobs:
        # For log probs of selected tokens
        log_probs_list = []
    
    for j in range(max_new_tokens):
        # Process only active sequences
        active_indices = torch.nonzero(active, as_tuple=True)[0]
        if len(active_indices) == 0:
            break  # All sequences have completed

        # Extract active sequences
        idx_active = idx.index_select(0, active_indices)

        # append stage - 1 special tokens at the end of the input if generating with right curriculum and we are at the step to do so
        if (j == seq_len - stage) and curr == 'right' and stage > 1:
            special_tokens = torch.full((idx_active.size(0), stage - 1), padded_token, dtype=idx.dtype, device=idx.device)
            # print('Padded tokens shape:', special_tokens.shape)
            idx_active = torch.cat([idx_active, special_tokens], dim=1)
            # print(f'Generating with right curriculum, appended {stage - 1} special tokens at step {j}')
            # print('New input:', idx_active[:2, :])
        
        # Crop if needed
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
        # print('Generation step {}: first input sequence is {}'.format(j, idx_cond[0,:]))
        output = model(input_ids=idx_cond)
        # print('Model positional embeddings used:', model.base_model.config.max_position_embeddings if hasattr(model.base_model.config, 'max_position_embeddings') else model.base_model.config.n_positions)
        # print('Norm of positional embeddings for the T+1 position', torch.linalg.norm(model.transformer.wpe.weight[seq_len, :]).item())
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
        
        # if j == seq_len - stage and curr == 'right' and stage > 1:
        #     print('Generated tokens at step {}: {}'.format(j, idx_next.squeeze(-1)))
            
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
        if (j == seq_len - stage) and curr == 'right' and stage > 1:
            # we add all the new tokens (special tokens + new one generated token)
            new_idx = torch.zeros((batch_size, idx.size(1) + stage), dtype=idx.dtype, device=idx.device)
            # print('Shape of new idx (at step {}):'.format(j), new_idx.shape)
            new_idx.fill_(eos_token)  # Fill with padding (EOS) by default
            new_idx[:, :-stage] = idx     # Copy existing tokens
            # Add special tokens for active sequences
            new_idx[active_indices, -stage:-1] = padded_token
            new_idx[active_indices, -1] = idx_next.squeeze(-1)  # Add new generated token
            idx = new_idx
        else:
            # default case: just add the new generated token
            new_idx = torch.zeros((batch_size, idx.size(1) + 1), dtype=idx.dtype, device=idx.device)
            # print('Shape of new idx:', new_idx.shape)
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
def evaluate_model(model, loader, T: int, verbose=False, return_len=False, temperature=1.0, do_sample=False, task_type='automaton', padded_input=False, stage=1, curr='left', hint_length=False, force_hint=None):
    model.eval()
    eos_id = model.config.eos_token_id
    correct, total, lengths = 0, 0, []
    for _ in range(5):
        batch = next(loader)
        inputs, targets = batch[0], batch[1]
        inputs, targets = inputs.to(model.device), targets.to(model.device)

        # Generate predictions
        if task_type == 'automaton':
            if hint_length:
                # Uniform plain-prompt path: [inputs, start, hint], let the model
                # generate. With force_hint=int, override the dataset's natural
                # hint with the chosen value (default 2 = final-state-only
                # internalization probe). With force_hint=None, use the dataset's
                # natural per-stage hint already at position T+1 of inputs.
                if force_hint is None:
                    prompt = inputs[:, :T+2]
                else:
                    hint_base = eos_id + 1 + (1 if padded_input else 0)
                    hint_tok = hint_base + (force_hint - 2)
                    hint_col = torch.full((inputs.size(0), 1), hint_tok, dtype=inputs.dtype, device=inputs.device)
                    prompt = torch.cat([inputs[:, :T+1], hint_col], dim=1)
                autoregressive_out = generate(model, prompt, max_new_tokens=10*T+1,
                                              temperature=temperature, do_sample=do_sample)
            elif not padded_input or stage == T+1 or curr in ('none', 'linear_composition') or curr.startswith('mix_'):
                # Plain prompt: inputs + start_state, let the model freely generate.
                # Used for: hard-removal eval, padded "final-only" stage T+1, padded `none`
                # baseline, mixture-distribution eval (no single stage to anchor on), and
                # linear_composition (no useful intermediate prefix).
                autoregressive_out = generate(model, inputs[:, :T+1], max_new_tokens=10*T+1, # index by T+1 in order to include the starting state
                                            temperature=temperature, do_sample=do_sample)
            elif curr == 'left':
                autoregressive_out = generate(model, inputs[:, :T+stage], max_new_tokens=10*T+1,
                                            temperature=temperature, do_sample=do_sample)
            elif curr == 'right':
                autoregressive_out = generate(model, inputs[:, :T+1], max_new_tokens=10*T+1,
                                            temperature=temperature, do_sample=do_sample,
                                            curr=curr, stage=stage,
                                            padded_token=model.config.eos_token_id+1)
        elif task_type == 'graph_connectivity':
            autoregressive_out = generate(model, inputs[:, :8*T+2], max_new_tokens=10*T+1,
                                        temperature=temperature, do_sample=do_sample)
        # autoregressive_out = torch.randint_like(targets, high=eos_id+1, low=0) # for debugging
        if verbose:
            print('predicted sequence', autoregressive_out[:5, :], 'target sequence', targets[:5, :])  
        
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
        # if verbose:
            # print('prediction index', pred_prev_indices)
            # print('target index', target_prev_indices)
        
        # Gather tokens using advanced indexing
        batch_indices = torch.arange(autoregressive_out.size(0), device=model.device)
        pred = autoregressive_out[batch_indices, pred_prev_indices]
        target = targets[batch_indices, target_prev_indices]
        # if verbose:
            # print('prediction token', pred, 'target token', target)
        
        # Update counts
        correct += ((pred == target) & valid).sum()
        total += targets.size(0)
    if return_len:
        return correct / total if total > 0 else torch.Tensor([0.0]), torch.cat(lengths, dim=0)
    else:
        return correct / total if total > 0 else torch.Tensor([0.0])

@torch.no_grad()
def evaluate_model_forced(model, loader, T: int, task_type='automaton', n_batches: int = 5, hint_length=False, padded_input=False, force_hint=2):
    """Forced single-token inference: deployment-time CoT-internalization probe.

    One forward pass on the natural inference prompt (input symbols + start state for
    automata; input + source/dest for graph_connectivity). Greedy argmax over the
    full vocabulary at the last prompt position; compare to the gold answer (token
    immediately before EOS in the target). No scratch tokens, no padding, no
    sampling -- the model is given exactly one slot to emit the answer.

    With hint_length=True, the prompt is extended by one slot containing a
    length-hint token (force_hint, default 2 = final-state-only). Forced argmax
    happens at this last slot and is compared to the gold final state.
    """
    model.eval()
    eos_id = model.config.eos_token_id
    if task_type == 'automaton':
        prompt_len = T + 1
    elif task_type == 'graph_connectivity':
        prompt_len = 8 * T + 2
    else:
        raise ValueError(f"Unknown task_type: {task_type}")

    correct, total = 0, 0
    for _ in range(n_batches):
        batch = next(loader)
        inputs, targets = batch[0], batch[1]
        inputs, targets = inputs.to(model.device), targets.to(model.device)

        prompt = inputs[:, :prompt_len]
        if hint_length:
            hint_base = eos_id + 1 + (1 if padded_input else 0)
            hint_tok = hint_base + (force_hint - 2)
            hint_col = torch.full((prompt.size(0), 1), hint_tok, dtype=prompt.dtype, device=prompt.device)
            prompt = torch.cat([prompt, hint_col], dim=1)
        logits = model(input_ids=prompt).logits[:, -1, :]
        pred = torch.argmax(logits, dim=-1)

        target_mask = targets == eos_id
        target_positions = torch.argmax(target_mask.float(), dim=1)
        valid = target_mask.any(dim=1) & (target_positions > 0)
        target_prev = torch.clamp(target_positions - 1, min=0)
        batch_idx = torch.arange(targets.size(0), device=model.device)
        gold = targets[batch_idx, target_prev]

        correct += ((pred == gold) & valid).sum()
        total += targets.size(0)
    return (correct / total) if total > 0 else torch.tensor(0.0, device=model.device)


class PositionMLP(torch.nn.Module):
    """
    Two-layer MLP mapping hidden states to vocab, matching the transformer FFN shape.
    """
    def __init__(self, d_model: int, d_hidden: int, init_std: float = 0.02):
        super().__init__()
        self.fc1 = torch.nn.Linear(d_model, d_hidden)
        self.act = NewGELUActivation()
        self.fc2 = torch.nn.Linear(d_hidden, d_model)
        self.reset_parameters(init_std)

    def reset_parameters(self, init_std: float):
        torch.nn.init.normal_(self.fc1.weight, mean=0.0, std=init_std)
        torch.nn.init.zeros_(self.fc1.bias)
        torch.nn.init.normal_(self.fc2.weight, mean=0.0, std=init_std)
        torch.nn.init.zeros_(self.fc2.bias)

    def forward(self, h):
        return self.fc2(self.act(self.fc1(h)))

class StagewiseLMWrapper(torch.nn.Module):
    """
    Uses the same base model everywhere except at target_pos (0-based), where a freshly
    initialized position-specific MLP is applied. Call reinit_stage_mlp() at each stage.
    """
    def __init__(self, base_model, target_pos: int):
        super().__init__()
        self.base_model = base_model
        # pick lm head for GPT2 / GPTNeoX
        if hasattr(base_model, "lm_head"):
            self.base_head = base_model.lm_head
        elif hasattr(base_model, "embed_out"):
            self.base_head = base_model.embed_out
        else:
            raise AttributeError("Base model has no lm_head or embed_out")
        self.target_pos = target_pos
        self.pos_mlp = None
        self.use_stage_mlp = False

    @property
    def config(self):
        return self.base_model.config

    @property
    def device(self):
        return next(self.parameters()).device

    def reinit_stage_mlp(self):
        cfg = self.base_model.config
        d_model = cfg.n_embd if hasattr(cfg, "n_embd") else cfg.hidden_size
        d_hidden = cfg.n_inner if hasattr(cfg, "n_inner") else cfg.intermediate_size
        init_std = getattr(cfg, "initializer_range", 0.02)
        self.pos_mlp = PositionMLP(d_model, d_hidden, init_std).to(self.device)
        self.use_stage_mlp = True

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if hasattr(self.base_model, "transformer"):      # GPT2
            backbone_out = self.base_model.transformer(
                input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )
        elif hasattr(self.base_model, "gpt_neox"):        # GPTNeoX
            backbone_out = self.base_model.gpt_neox(
                input_ids=input_ids,
                attention_mask=attention_mask,
                **kwargs,
            )
        else:
            raise AttributeError("Unsupported backbone: expected transformer or gpt_neox")
        hidden_states = backbone_out[0]  # (B, S, D)

        if self.use_stage_mlp and self.pos_mlp is not None and self.target_pos < hidden_states.size(1):
            left = hidden_states[:, :self.target_pos, :]
            mid = self.pos_mlp(hidden_states[:, self.target_pos, :]).unsqueeze(1)
            right = hidden_states[:, self.target_pos + 1:, :]
            hidden_states = torch.cat([left, mid, right], dim=1)
        
        logits = self.base_head(hidden_states)

        return CausalLMOutputWithCrossAttentions(
            loss=None,
            logits=logits,
            past_key_values=getattr(backbone_out, "past_key_values", None),
            hidden_states=getattr(backbone_out, "hidden_states", None),
            attentions=getattr(backbone_out, "attentions", None),
            cross_attentions=None,
        )

def reinit_attention_blocks(model: torch.nn.Module):
    """
    GPT-2-style attention reinitialization.
    """
    config = getattr(model, "config", None)
    init_std = getattr(config, "initializer_range", 0.02)
    n_layer = getattr(config, "n_layer", None)

    def _init_linear(linear, std):
        torch.nn.init.normal_(linear.weight, mean=0.0, std=std)
        if linear.bias is not None:
            torch.nn.init.zeros_(linear.bias)

    for mod in model.modules():
        name = mod.__class__.__name__

        if name == "GPT2Attention":
            # GPT-2: c_attn (QKV) uses unscaled init
            _init_linear(mod.c_attn, init_std)

            # GPT-2: c_proj uses scaled init
            if n_layer is None:
                raise ValueError("n_layer must be set in config for GPT-2 init")
            scaled_std = init_std / math.sqrt(2 * n_layer)
            _init_linear(mod.c_proj, scaled_std)

        elif name == "GPTNeoXAttention":
            # NeoX-style attention does NOT use GPT-2 residual scaling
            for child in mod.modules():
                if isinstance(child, torch.nn.Linear):
                    _init_linear(child, init_std)