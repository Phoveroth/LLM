import pickle

class new_tk_class:

    def __init__(self):
        with open("tokenization/shakespeare/shakespeare.txt", "r", encoding="utf-8") as f:
            self.training_text = f.read()
        
        self.vocab = list(set(self.training_text))
        self.vocab.sort()

    def decode(self, idx):
        text = ""
        for i in idx:
            text += self.vocab[i]
        return text

    def encode(self, text):
        idx = []
        for c in text:
            idx.append(self.vocab.index(c))
        return idx