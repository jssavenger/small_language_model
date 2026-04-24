# The Turkish Small Language Model
# Powered by Emin Ocak

# PyTorch
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

# Tokenizer
import tiktoken
enc = tiktoken.get_encoding("o200k_base")

# Pathlib
from pathlib import Path

_CURRENT_PATH = Path(__file__).parent
_DATASET_PATH = _CURRENT_PATH / "dataset" / "data.txt"

# Embedding Dimension: The feature of the word.
# Sequence Lenght: One sentence contains {0-1-2-3...} word.

# Device Setting
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"\nDevice: {device}\n")

def read_dataset(path):
    with open(path, "r", encoding="utf-8") as f:
        dataset = f.read()
    return dataset

def tokenizer(data):
    token_ids = enc.encode(data)
    tokens = [enc.decode([token_id]) for token_id in token_ids]
    return token_ids, tokens

dataset = read_dataset(_DATASET_PATH)
token_ids, tokens = tokenizer(dataset)

# Vocab Size
vocab_size = len(tokens)

# Word to ID & ID to Word
id_to_word = {id: enc.decode([word]) for id, word in enumerate(token_ids)}
word_to_id = {word: id for id, word in id_to_word.items()}

# X train & Y train
X_train = torch.tensor([token_ids[:-1]]).to(device)
Y_trian = torch.tensor([token_ids[1:]]).to(device)

class SmallLanguageModel(nn.Module):
    def __init__(self, vocab_size, max_seg_length):
        super(SmallLanguageModel, self).__init__()
    
        self.vocab_size     = vocab_size
        self.max_seg_length = max_seg_length
        self.embedding_dim  = 128 # The 128 feature for one token
        self.num_heads      = 4   # For Multi-Head Attention. Head Number: 128 / 4 = 32
        self.head_dim       = self.embedding_dim // self.num_heads

        self.token_embedding    = nn.Embedding(self.vocab_size, self.embedding_dim).to(device)
        self.position_embedding = nn.Embedding(self.max_seg_length, self.embedding_dim).to(device)

        self.query_layer = nn.Linear(self.embedding_dim, self.embedding_dim).to(device)
        self.key_layer = nn.Linear(self.embedding_dim, self.embedding_dim).to(device)
        self.value_layer = nn.Linear(self.embedding_dim, self.embedding_dim).to(device) 

        self.norm1 = nn.LayerNorm(self.embedding_dim, self.embedding_dim * 4).to(device)
        self.norm2 = nn.LayerNorm(self.embedding_dim * 4, self.embedding_dim).to(device)

        self.ffn1  = nn.Linear(self.embedding_dim, self.embedding_dim * 4).to(device)
        self.ffn2  = nn.Linear(self.embedding_dim * 4, self.embedding_dim).to(device)

        self.relu  = nn.ReLU()

        self.lm_head = nn.Linear(self.embedding_dim, self.vocab_size).to(device)
    def forward(self, x):
        positions_ids    = torch.arange(start=0, end=x.size(1)).to(device)
        position_vectors = self.position_embedding(positions_ids)
        token_vectors    = self.token_embedding(x).to(device)
        final_embeddings = token_vectors + position_vectors

        # Self-Attention
        Q = self.query_layer(final_embeddings)
        K = self.key_layer(final_embeddings)
        V = self.value_layer(final_embeddings)

        # Multi-Head Attention
        batch_size = x.size(0)
        seq_length = x.size(1)
        
        Q_separated = Q.view(batch_size, seq_length, self.num_heads, self.head_dim)
        K_separated = K.view(batch_size, seq_length, self.num_heads, self.head_dim)
        V_separated = V.view(batch_size, seq_length, self.num_heads, self.head_dim)
        
        Q_heads = Q_separated.transpose(1, 2)
        K_heads = K_separated.transpose(1, 2)
        V_heads = V_separated.transpose(1, 2)