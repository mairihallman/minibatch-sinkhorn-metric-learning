"""Convert static vectors for generate_embeddings.py.

This is a reconstruction. The original conversion recipe was not recorded.
Place GoogleNews-vectors-negative300.bin.gz and the extracted
glove.840B.300d.txt and crawl-300d-2M-subword.bin in models/, then run
python src/convert_static_vectors.py. Keep the .npy files beside the .kv files.
"""

import numpy as np
from gensim.models import KeyedVectors
from gensim.models.fasttext import load_facebook_vectors


if __name__ == "__main__":
    kv = KeyedVectors.load_word2vec_format(
        "models/GoogleNews-vectors-negative300.bin.gz", binary=True)
    kv.save("models/word2vec-google-news-300.kv")
    del kv

    # gensim's text loader breaks on this file bc a few tokens contain spaces
    words, vectors = [], []
    with open("models/glove.840B.300d.txt", encoding="utf-8", newline="\n") as f:
        for line in f:
            word, *values = line.rstrip("\n").rsplit(" ", 300)
            words.append(word)
            vectors.append(np.array(values, dtype=np.float32))
    kv = KeyedVectors(vector_size=300)
    kv.add_vectors(words, np.stack(vectors))
    del words, vectors
    kv.save("models/glove-840B-300d.kv")
    del kv

    kv = load_facebook_vectors("models/crawl-300d-2M-subword.bin")
    kv.save("models/fasttext-crawl-2M-subword.kv")
