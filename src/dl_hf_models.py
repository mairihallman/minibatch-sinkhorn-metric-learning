"""
Download the sentence-transformers models used by generate_embeddings.py into
./models/ for local use.

    python src/dl_hf_models.py
    python src/dl_hf_models.py --models all-mpnet-base-v2

Each model is saved to {model_dir}/{name}/ (matching the local path
generate_embeddings.py looks for via resolve_model_path). The static word2vec /
glove / fasttext .kv files are handled separately (see convert_static_vectors.py).
"""

import argparse
import os

# short name -> HF id
ST_IDS = {
    "all-mpnet-base-v2": "sentence-transformers/all-mpnet-base-v2",
    "bge-large-en-v1.5" : "BAAI/bge-large-en-v1.5"
}
REVISIONS = {
    "all-mpnet-base-v2": "e8c3b32edf5434bc2275fc9bab85f82640a19130",
    "bge-large-en-v1.5": "d4aa6901d3a41ba39fb536a557fa166f842b0e09",
}
ALL = list(ST_IDS.keys())


def download_sentence_transformer(name, hf_id, model_dir):
    from sentence_transformers import SentenceTransformer

    out_dir = os.path.join(model_dir, name)
    print(f"[sentence-transformers] {hf_id} -> {out_dir}")
    model = SentenceTransformer(hf_id, revision=REVISIONS[name])
    model.save(out_dir)
    print(f"  saved (dim={model.get_sentence_embedding_dimension()})")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", choices=ALL, default=ALL,
                        help="Which models to download (default: all).")
    parser.add_argument("--model_dir", type=str, default="models",
                        help="Destination root (default: models/).")
    args = parser.parse_args()

    os.makedirs(args.model_dir, exist_ok=True)
    for name in args.models:
        download_sentence_transformer(name, ST_IDS[name], args.model_dir)

    print("\nAll requested models downloaded.")


if __name__ == "__main__":
    main()
