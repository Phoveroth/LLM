from dataclasses import dataclass
import sys
sys.path.append('tokenization')
import tokenizer
tk = tokenizer.Tokenizer("wiki20k")

# 2,008,117,486 tokens
# CONFIG
@dataclass
class GPTConfig:
    # Model Parameters
    vocab_size = len(tk.vocab)+1                                     # 6144
    accum_steps = 16  #16                                              # 1
    batch_size = 16  #16   #256
    time_size = 512                                                 # 32
    n_embd = 768                                                   # 64
    n_layer = 12                                                    # 4
    n_head = 12                                                     # 4
    # Other Parameters
    assert n_embd % n_head == 0
    head_size = n_embd // n_head
    nazli = False
    # Training Parameters
    train_one_text = False
    train_text_encoded = "realids+wiki20k"                              # "realids+6k" "shakespeare_result"
    train_folder_encoded = "wikipedia_texts/texts_encoded"
    val_folder_encoded = "wikipedia_texts/texts_val_encoded"
    max_lr = 6e-4
    min_lr = 1e-5
    warmup_steps = 3000 # 400
    total_steps = 20000 # 17000
    reset_steps = 1000 if False else total_steps - warmup_steps     # Cosine Annealing Warm Restarts or Cosine Annealing
    dropout = 0.1                                                 # 0.2
    weight_decay = 0.01
    device = "cuda"
    log_period = 20
    log_val_period = 100
    log_file = True
    # Generation Parameters
    n_new_tokens = 3000
    n_max_convo = 500