# 

# src/tokenizer.py
import tiktoken


class TiktokenTokenizer:
    def __init__(self, encoding_name="cl100k_base"):
        self.encoding_name = encoding_name
        self.enc = tiktoken.get_encoding(encoding_name)

    @property
    def vocab_size(self):
        return self.enc.n_vocab

    def encode(self, s):
        return self.enc.encode(s, disallowed_special=())

    def decode(self, ids):
        return self.enc.decode(ids)

    def save(self, path):
        # sirf naam save hota hai, poora vocab nahi
        with open(path, "w", encoding="utf-8") as f:
            f.write(self.encoding_name)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            return cls(f.read().strip())