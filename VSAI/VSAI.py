if __name__ == "__main__":
    print("Wrong File")
    exit()

import torch
import torch.nn as nn
from torch.nn import functional as F
import os
import pickle
import time
import math
import lr_scheduler_graph
from VSAIConfig import *

class VSAIModel(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.embed_table = nn.Embedding(config.vocab_size, config.n_embd)
        self.position_table = nn.Embedding(config.time_size, config.n_embd)
        self.blocks = nn.Sequential(*[Block(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.config = config

        self.lm_head.weight = self.embed_table.weight

        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            std = 0.02
            if hasattr(module, "init_scale"):
                std *= (2 * self.config.n_layer) ** -0.5
            torch.nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
    
    def forward(self, idx, target=None):
        # idx = B, T
        B, T = idx.shape
        tokens_embedded = self.embed_table(idx)       # B, T, C
        positions_embedded = self.position_table(torch.arange(T, dtype=torch.long, device=idx.device)) # B, T, C
        x = tokens_embedded + positions_embedded
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if target is not None:
            # logits = B, T, V
            # target = B, T
            
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), target.view(-1))
        
        return logits, loss

    def generate(self, idx, n_new_tokens):
        start_time = time.perf_counter()
        # idx = B, T
        self.eval()
        with torch.no_grad():
            p = 1
            for i in range(n_new_tokens):
                if i * 100 / n_new_tokens >= 10 * p:
                    print(f"Loading {i * 100 / n_new_tokens}%")
                    p += 1
                # crop input to last accepted tokens
                idx_cropped = idx[:, -self.config.time_size:]
                # pass the input through the model
                logits, loss = self(idx_cropped)
                # focus on last index
                logits = logits[:, -1, :] # B, 1, V 
                # calculate the probabilites
                probs = F.softmax(logits, dim=-1)
                # make decision
                next_id = torch.multinomial(probs, num_samples=1) # B, 1, 1
                # append to the sequence
                idx = torch.cat((idx, next_id), dim=1) # B, T+1
        self.train()
        print(f"\n\n\n\n\n\n---------------------------------\nTIME TOOK:{time.perf_counter() - start_time}\n----------------------------\n\n")
        return idx
    
    def generate_conversation(self, idx, max_length):
        # idx = B, T
        self.eval()
        with torch.no_grad():
            p = 0
            while True:
                # crop input to last accepted tokens
                idx_cropped = idx[:, -self.config.time_size:]
                # pass the input through the model
                logits, loss = self(idx_cropped)
                # focus on last index
                logits = logits[:, -1, :] # B, 1, V 
                # calculate the probabilites
                probs = F.softmax(logits, dim=-1)
                # make decision
                next_id = torch.multinomial(probs, num_samples=1) # B, 1, 1
                # append to the sequence
                idx = torch.cat((idx, next_id), dim=1) # B, T+1
                p += 1
                if p > max_length or tk.decode([next_id.item()]) == "\n":
                    break
        self.train()
        
        return idx

class Block(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        # self.mha = MultiHeadAttention(config)
        self.s_att = SelfAttention(config)
        self.ffwd = MLP(config)
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.ln2 = nn.LayerNorm(config.n_embd)

    def forward(self, x):
        # x = B, T, C
        x = x + self.s_att(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x
    
class SelfAttention(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.combined = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.proj.init_scale = 1
        self.n_embd = config.n_embd
        self.n_head = config.n_head
        # self.register_buffer("tril", torch.tril(torch.ones(config.time_size, config.time_size)).view(1, 1, config.time_size, config.time_size))

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.combined(x) # B, T, 3*C
        q, k, v = qkv.split(self.n_embd, dim=2) # B, T, 3
        q = q.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # B, nh, T, hs
        k = k.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # B, nh, T, hs
        v = v.view(B, T, self.n_head, C // self.n_head).transpose(1, 2) # B, nh, T, hs

        # normal attention
        # attention = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(k.size(-1)))
        # attention = attention.masked_fill(self.tril[:,:,:T,:T] == 0, float("-inf"))
        # attention = F.softmax(attention, dim=-1)
        # out = attention @ v # B, nh, T, T @ B, nh, T, hs = B, nh, T, hs

        # flash attention!!!
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        out = out.transpose(1, 2).contiguous().view(B, T, C)
        out = self.proj(out)
        return out

class MLP(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.mlp_fl = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.mlp_ac = nn.GELU(approximate='tanh') # could use relu
        self.mlp_sl = nn.Linear(4 * config.n_embd, config.n_embd)
        self.mlp_sl.init_scale = 1

    def forward(self, x):
        x = self.mlp_fl(x)
        x = self.mlp_ac(x)
        x = self.mlp_sl(x)
        return x

""" class MultiHeadAttention(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.heads = nn.ModuleList([Head(config) for _ in range(config.n_head)])
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        # x = B, T, C
        out = torch.cat([head(x) for head in self.heads], dim=-1) # B, T, C
        out = self.dropout(self.proj(out))
        return out

class Head(nn.Module):
    
    def __init__(self, config):
        super().__init__()
        self.k = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.q = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.v = nn.Linear(config.n_embd, config.head_size, bias=False)
        self.register_buffer("tril", torch.tril(torch.ones(config.time_size, config.time_size)))
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        B, T, C = x.shape
        k = self.k(x) # B, T, H
        q = self.q(x) # B, T, H

        wei = q @ k.transpose(-2, -1) * C**-0.5 # B, T, T
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        wei = F.softmax(wei, dim=-1)
        wei = self.dropout(wei)

        v = self.v(x) # B, T, H
        out = wei @ v # B, T, T @ B, T, H = B, T, H
        return out """