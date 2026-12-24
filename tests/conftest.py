import sys
import types


class FakeSentenceTransformer:
    def __init__(self, model_name):
        self.model_name = model_name

    def encode(self, text, normalize_embeddings=True):
        import numpy as np

        value = sum(ord(character) for character in text) % 997
        vector = np.zeros(384, dtype=np.float32)
        vector[value % 384] = 1.0
        return vector


fake_sentence_transformers = types.ModuleType("sentence_transformers")
fake_sentence_transformers.SentenceTransformer = FakeSentenceTransformer
sys.modules.setdefault("sentence_transformers", fake_sentence_transformers)
