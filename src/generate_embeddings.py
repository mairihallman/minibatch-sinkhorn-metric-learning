"""
Embed ag_news or dbpedia_14 into L2-normalized document vectors (RUNNING.md, section 1).

Models and pooling:
  word2vec, glove, fasttext (d=300)  mean of token vectors (see embed_static_pooled)
  all-mpnet-base-v2 (d=768)          mean pooling over non-padding tokens
  bge-large-en-v1.5 (d=1024)         [CLS] pooling

Internal normalization is removed from the sentence-transformer models. After pooling,
every document vector is L2-normalized with its norm floored at 1e-8.

Texts are truncated once up front to a shared all-mpnet-base-v2 token budget (default
382, leaving room for [CLS] and [SEP]) so every model sees the same text. See
truncate_sentences for the trimming steps. Pass --max_length 0 to disable truncation.
"""

import argparse
import gc
import os
import string

import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


STATIC_CFG = {
    "word2vec": {
        "file": "word2vec-google-news-300.kv",
        "subword": False,
        "strip_punct": True,
    },
    "glove": {
        "file": "glove-840B-300d.kv",
        "subword": False,
        "strip_punct": False,
    },
    "fasttext": {
        "file": "fasttext-crawl-2M-subword.kv",
        "subword": True,
        "strip_punct": False,
    },
}

STATIC_MODELS = list(STATIC_CFG.keys())
ST_MODELS = ["all-mpnet-base-v2", "bge-large-en-v1.5"]
ALL_MODELS = STATIC_MODELS + ST_MODELS

# reference tokenizer for shared truncation; required unless --max_length 0
REF_TOKENIZER = "all-mpnet-base-v2"


# rule-based, no NLTK data download needed
from nltk.tokenize import TreebankWordTokenizer  # noqa: E402

_tokenizer = TreebankWordTokenizer()
_punct = set(string.punctuation)

# sklearn's stop word list needs no download
_stop_words = ENGLISH_STOP_WORDS


def is_junk_token(tok: str) -> bool:
    return tok.lower() in _stop_words or not any(c.isalnum() for c in tok)



def load_dataset_splits(dataset: str, data_dir: str):
    """Return {split_name: (sentences: list[str], labels: np.int32 array)}."""
    from datasets import load_from_disk

    if dataset == "ag_news":
        ds = load_from_disk(data_dir)
        out = {}
        for split in ("train", "test"):
            d = ds[split]
            sentences = list(d["text"])
            labels = np.array(d["label"], dtype=np.int32)
            out[split] = (sentences, labels)
            print(f"  {split}: {len(sentences)} examples")
        return out

    if dataset == "dbpedia_14":
        ds = load_from_disk(data_dir)
        out = {}
        for split in ("train", "test"):
            d = ds[split]
            sentences = [f"{t} {c}" for t, c in zip(d["title"], d["content"])]
            labels = np.array(d["label"], dtype=np.int32)  # already 0-indexed
            out[split] = (sentences, labels)
            print(f"  {split}: {len(sentences)} examples")
        return out

    


def l2_normalize_rows(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)
    norms = np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-8)
    return (X / norms).astype(np.float32)


def _largest_hi_within_budget(lo, hi_lo, hi_hi, count_fn, max_length):
    """Return the largest hi in [hi_lo, hi_hi] with count_fn(lo, hi) <= max_length.

    Requires count_fn(lo, hi) to be non-decreasing in hi and <= max_length at hi_lo.
    """
    best = hi_lo
    a, b = hi_lo, hi_hi
    while a <= b:
        mid = (a + b) // 2
        if count_fn(lo, mid) <= max_length:
            best = mid
            a = mid + 1
        else:
            b = mid - 1
    return best


def _smallest_lo_within_budget(hi, lo_lo, lo_hi, count_fn, max_length):
    """Return the smallest lo in [lo_lo, lo_hi] with count_fn(lo, hi) <= max_length.

    Requires count_fn(lo, hi) to be non-increasing in lo and <= max_length at lo_hi.
    """
    best = lo_hi
    a, b = lo_lo, lo_hi
    while a <= b:
        mid = (a + b) // 2
        if count_fn(mid, hi) <= max_length:
            best = mid
            b = mid - 1
        else:
            a = mid + 1
    return best


def truncate_sentences(sentences, max_length, tokenizer):
    """Truncate each sentence to <= max_length tokens of tokenizer (excluding special
    tokens).

    Sentences within budget are returned unchanged and not counted. Non-content tokens
    are Treebank tokens that are English stop words or have no alphanumeric characters.
    Over-budget sentences are sliced on Treebank spans (verbatim substrings) until they
    fit:

      1. Trim trailing non-content tokens until the sentence fits or none remain.
      2. If still over budget, trim leading non-content tokens the same way.
      3. If still over budget, hard-trim tokens from the end regardless of content.

    Each step binary-searches over Treebank span boundaries. This assumes token count
    does not shrink when the window grows. Returns (truncated_sentences, step_counts),
    where step_counts maps 1, 2 and 3 to how many sentences finished at each step.
    """
    enc = tokenizer(list(sentences), add_special_tokens=False, truncation=False,
                     verbose=False)  # suppresses the >max_length warning
    lengths = [len(ids) for ids in enc["input_ids"]]

    def count_tokens(text):
        if not text:
            return 0
        return len(tokenizer(text, add_special_tokens=False, truncation=False,
                              verbose=False)["input_ids"])

    out = []
    step_counts = {1: 0, 2: 0, 3: 0}
    for sent, length in zip(sentences, lengths):
        if length <= max_length:
            out.append(sent)
            continue

        spans = list(_tokenizer.span_tokenize(sent))
        n = len(spans)

        def window_text(lo, hi):
            return sent[spans[lo][0]:spans[hi - 1][1]] if hi > lo else ""

        def count(lo, hi):
            return count_tokens(window_text(lo, hi))

        junk = [is_junk_token(sent[s:e]) for s, e in spans]

        # step 1: trim junk off the end. spans[hi_min:n] = maximal trailing junk run
        hi_min = n
        while hi_min > 0 and junk[hi_min - 1]:
            hi_min -= 1

        if count(0, hi_min) <= max_length:
            hi = _largest_hi_within_budget(0, hi_min, n, count, max_length)
            out.append(window_text(0, hi))
            step_counts[1] += 1
            continue
        hi = hi_min

        # step 2: trim junk off the start, hi stays at hi_min.
        # spans[:lo_max] = maximal leading junk run
        lo_max = 0
        while lo_max < hi and junk[lo_max]:
            lo_max += 1

        if count(lo_max, hi) <= max_length:
            lo = _smallest_lo_within_budget(hi, 0, lo_max, count, max_length)
            out.append(window_text(lo, hi))
            step_counts[2] += 1
            continue
        lo = lo_max

        # step 3: hard-trim off the end (may remove content; always terminates)
        hi = _largest_hi_within_budget(lo, lo, hi, count, max_length)
        out.append(window_text(lo, hi))
        step_counts[3] += 1

    return out, step_counts


def tokenize(sentence: str, strip_punct: bool):
    tokens = _tokenizer.tokenize(sentence)
    if strip_punct:
        tokens = [t for t in tokens if not all(c in _punct for c in t)]
    return tokens


def embed_static_pooled(sentences, kv, cfg):
    """Return unnormalized mean-pooled static vectors of shape (N, d), float32.

    With cfg["subword"] (FastText), out-of-vocabulary tokens use character n-grams
    (zeros on KeyError). Otherwise lookup tries original case, then lowercase, then
    zeros. Zero vectors count in the mean. Sentences with no tokens get a zero vector.
    """
    dim = kv.vector_size
    use_subword = cfg["subword"]
    strip_punct = cfg["strip_punct"]

    pooled = np.zeros((len(sentences), dim), dtype=np.float32)

    for i, sent in enumerate(sentences):
        tokens = tokenize(sent, strip_punct=strip_punct)
        if not tokens:
            continue

        vecs = []
        for tok in tokens:
            if use_subword:
                try:
                    vecs.append(kv[tok])
                except KeyError:
                    vecs.append(np.zeros(dim, dtype=np.float32))
            else:
                if tok in kv:
                    vecs.append(kv[tok])
                elif tok.lower() in kv:
                    vecs.append(kv[tok.lower()])
                else:
                    vecs.append(np.zeros(dim, dtype=np.float32))

        pooled[i] = np.asarray(vecs, dtype=np.float32).mean(axis=0)

    return pooled


def resolve_model_path(name, model_dir):
    local = os.path.join(model_dir, name)
    if not os.path.isdir(local):
        raise FileNotFoundError(
            f"Local model dir not found: {local}. Download it first "
            f"with python src/dl_hf_models.py."
        )
    return local


def embed_sentence_transformer_pooled(sentences, model, batch_size):
    """Encode sentences with model into an (N, d) float32 array.

    Disables normalize_embeddings and leaves model.max_seq_length unchanged. Callers
    strip any Normalize module first and apply l2_normalize_rows afterward.
    """
    emb = model.encode(
        list(sentences),
        batch_size=batch_size,
        convert_to_numpy=True,
        normalize_embeddings=False,  # own L2 norm below, same for every model
        show_progress_bar=True,
    )
    return np.asarray(emb, dtype=np.float32)


def save_pooled(pooled, labels, out_root, dataset, model, split):
    out_dir = os.path.join(out_root, dataset, model)
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, f"{split}.npz")
    np.savez(out_path, pooled=pooled.astype(np.float32), labels=labels.astype(np.int32))
    size_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"    wrote {out_path}  shape={pooled.shape}  ({size_mb:.1f} MB)")


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", choices=["ag_news", "dbpedia_14"],
                        default="ag_news")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=ALL_MODELS,
                        help="One or more models to embed (default: all).")
    parser.add_argument("--data_dir", type=str, default=None,
                        help="Dataset dir for ag_news/dbpedia_14 (default: data/{dataset}). ")
    parser.add_argument("--model_dir", type=str, default="models",
                        help="Holds the static *.kv files and any local HF model dirs.")
    parser.add_argument("--out_root", type=str, default="embeddings",
                        help="Output root; files go to {out_root}/{dataset}/{model}/{split}.npz")
    parser.add_argument("--batch_size", type=int, default=256,
                        help="Batch size for sentence-transformers encoding.")
    parser.add_argument("--max_length", type=int, default=382,
                        help="Shared truncation budget in all-mpnet-base-v2 tokens, "
                             "applied to every model (382 = mpnet's 384-token "
                             "limit minus the [CLS]/[SEP] it adds back). See "
                             "truncate_sentences for the trimming recipe. <= 0 disables "
                             "truncation.")
    args = parser.parse_args()

    data_dir = args.data_dir or os.path.join("data", args.dataset)

    print(f"Loading {args.dataset} from {data_dir} ...")
    splits = load_dataset_splits(args.dataset, data_dir)


    # shared truncation so every model sees the same text span. max_length <= 0
    # skips it and the reference tokenizer too (e.g. static-only runs)
    max_length = args.max_length if args.max_length and args.max_length > 0 else None
    step_counts = {split: {1: 0, 2: 0, 3: 0} for split in splits}
    if max_length is not None:
        from transformers import AutoTokenizer

        ref_dir = os.path.join(args.model_dir, REF_TOKENIZER)
        if not os.path.isdir(ref_dir):
            raise FileNotFoundError(
                f"Reference tokenizer dir not found: {ref_dir}. It is required to "
                f"truncate to a shared token budget; download {REF_TOKENIZER} first "
                f"or pass --max_length 0 to disable truncation."
            )
        print(f"Truncating to <= {max_length} {REF_TOKENIZER} tokens ({ref_dir}) ...")
        ref_tok = AutoTokenizer.from_pretrained(ref_dir)
        for split, (sents, labels) in splits.items():
            truncated, step_counts[split] = truncate_sentences(sents, max_length, ref_tok)
            splits[split] = (truncated, labels)

    print(f"\nModels: {args.models}")
    print(f"Output root: {args.out_root}/{args.dataset}/\n")

    for model_name in args.models:
        print(f"=== {model_name} ===")

        if model_name in STATIC_MODELS:
            from gensim.models import KeyedVectors

            cfg = STATIC_CFG[model_name]
            kv_path = os.path.join(args.model_dir, cfg["file"])
            print(f"  loading {kv_path} ...")
            kv = KeyedVectors.load(kv_path)
            for split, (sentences, labels) in splits.items():
                print(f"  embedding {split} ({len(sentences)} sentences) ...")
                pooled = embed_static_pooled(sentences, kv, cfg)
                pooled = l2_normalize_rows(pooled)
                save_pooled(pooled, labels, args.out_root, args.dataset, model_name, split)
            del kv

        elif model_name in ST_MODELS:
            import torch
            from sentence_transformers import SentenceTransformer

            device = "cuda" if torch.cuda.is_available() else "cpu"
            path = resolve_model_path(model_name, args.model_dir)
            print(f"  loading {path} (device={device}) ...")
            model = SentenceTransformer(path, device=device)
            model = SentenceTransformer(modules=[mod for mod in model if type(mod).__name__ != "Normalize"],
                        device=device)
            for split, (sentences, labels) in splits.items():
                print(f"  embedding {split} ({len(sentences)} sentences) ...")
                pooled = embed_sentence_transformer_pooled(sentences, model, args.batch_size)
                pooled = l2_normalize_rows(pooled)
                save_pooled(pooled, labels, args.out_root, args.dataset, model_name, split)
            del model
            if device == "cuda":
                torch.cuda.empty_cache()

        gc.collect()

    print("\nSummary:")
    total_counts = {1: 0, 2: 0, 3: 0}
    for split in splits:
        counts = step_counts[split]
        n_trunc = sum(counts.values())
        print(f"  {split}: {n_trunc} sentences truncated")
        if n_trunc:
            for step in (1, 2, 3):
                pct = 100.0 * counts[step] / n_trunc
                print(f"    step {step}: {counts[step]} ({pct:.1f}%)")
        for step in (1, 2, 3):
            total_counts[step] += counts[step]

    total_trunc = sum(total_counts.values())
    if total_trunc:
        print(f"  overall: {total_trunc} sentences truncated")
        for step in (1, 2, 3):
            pct = 100.0 * total_counts[step] / total_trunc
            print(f"    step {step}: {total_counts[step]} ({pct:.1f}%)")

    print("\nDone.")


if __name__ == "__main__":
    main()
