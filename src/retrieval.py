"""Retrieval of past tickets and their answers.

The answer-suggestion component retrieves the most similar resolved ticket
and returns its answer. Two encoders are supported:

* ``tfidf``  - cheap, no download, good enough for a baseline.
* ``sbert``  - ``sentence-transformers/all-MiniLM-L6-v2``, run on CPU.

Retrieval quality is measured with Recall@k and MRR, computed on the
(left-out) answer itself: a hit counts when the retrieved answer matches the
held-out answer for that ticket.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


def build_tfidf_index(texts, *, ngram_range=(1, 2), min_df=2, max_df=1.0):
    """Fit a TF-IDF vectoriser and transform the corpus.

    ``min_df`` is clamped against the corpus size. The default of 2 requires a
    term to appear in two documents, which throws away every term when the
    corpus has only a handful of short documents.
    """
    texts = list(texts)
    effective_min_df = max(1, min(min_df, max(1, len(texts) // 2)))
    vectorizer = TfidfVectorizer(
        ngram_range=ngram_range, min_df=effective_min_df, max_df=max_df,
        sublinear_tf=True, strip_accents="unicode",
    )
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix


def retrieve_tfidf(query_texts, index_matrix, vectorizer, *, top_k: int = 5) -> np.ndarray:
    """Return the top-k corpus row indices for each query."""
    query_matrix = vectorizer.transform(query_texts)
    scores = linear_kernel(query_matrix, index_matrix)
    top_k = min(top_k, scores.shape[1])
    # argpartition avoids sorting the whole similarity matrix.
    candidates = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
    ordered = np.argsort(-np.partition(scores, top_k - 1, axis=1)[:, :top_k], axis=1)
    return np.take_along_axis(candidates, ordered, axis=1)


def retrieve_sbert(
    query_texts,
    corpus_texts,
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    top_k: int = 5,
    batch_size: int = 64,
    device: str = "cpu",
):
    """Embed queries and corpus with a Sentence-Transformer and retrieve top-k.

    Returns ``(top_k_indices, similarity_scores)``.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    corpus_emb = model.encode(
        list(corpus_texts), batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    query_emb = model.encode(
        list(query_texts), batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    scores = query_emb @ corpus_emb.T
    top_k = min(top_k, scores.shape[1])
    candidates = np.argpartition(-scores, top_k - 1, axis=1)[:, :top_k]
    ordered = np.argsort(-np.take_along_axis(scores, candidates, axis=1), axis=1)
    return np.take_along_axis(candidates, ordered, axis=1), np.take_along_axis(scores, candidates, axis=1)


def recall_at_k(retrieved_indices, hit_matrix, *, ks=(1, 3, 5, 10)) -> dict:
    """Recall@k: the share of queries where a correct answer appears in the top k.

    ``retrieved_indices`` is a (n_queries, top_k) array of corpus row indices;
    ``hit_matrix`` is a (n_queries, n_corpus) boolean matrix marking which
    corpus rows hold the right answer for each query.
    """
    retrieved_indices = np.asarray(retrieved_indices)
    hit_matrix = np.asarray(hit_matrix)
    results = {}
    for k in ks:
        k = min(k, retrieved_indices.shape[1])
        hits = hit_matrix[np.arange(len(retrieved_indices))[:, None], retrieved_indices[:, :k]].any(axis=1)
        results[f"recall@{k}"] = round(float(hits.mean()), 4)
    return results


def mean_reciprocal_rank(retrieved_indices, hit_matrix) -> float:
    """MRR: the mean of 1/rank of the first correct answer (0 if never found)."""
    retrieved_indices = np.asarray(retrieved_indices)
    hit_matrix = np.asarray(hit_matrix)
    rr = []
    for row, hits in zip(retrieved_indices, hit_matrix):
        positions = np.nonzero(hits[row])[0]
        rr.append(1.0 / (positions[0] + 1) if len(positions) else 0.0)
    return round(float(np.mean(rr)), 4) if rr else float("nan")


def build_hit_matrix(query_answers, corpus_answers) -> np.ndarray:
    """Boolean matrix marking, for each query, which corpus answers are correct.

    Two tickets count as a match when their normalised answers are identical,
    which is the only way to check a retrieval hit without a human grader.
    """
    def norm(value: str) -> str:
        return " ".join(str(value).lower().split())

    corpus_map: dict[str, list[int]] = {}
    for idx, answer in enumerate(corpus_answers):
        corpus_map.setdefault(norm(answer), []).append(idx)

    matrix = np.zeros((len(query_answers), len(corpus_answers)), dtype=bool)
    for qi, answer in enumerate(query_answers):
        for ci in corpus_map.get(norm(answer), []):
            matrix[qi, ci] = True
    return matrix


def evaluate_retrieval(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    text_col: str = "text",
    answer_col: str = "answer",
    method: str = "tfidf",
    top_k: int = 10,
    max_corpus: int | None = 20000,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> dict:
    """Retrieve answers for the test tickets and score the retrieval."""
    corpus = train_df.dropna(subset=[answer_col]).reset_index(drop=True)
    queries = test_df.dropna(subset=[answer_col]).reset_index(drop=True)

    if max_corpus is not None and len(corpus) > max_corpus:
        corpus = corpus.sample(max_corpus, random_state=42).reset_index(drop=True)

    if method == "sbert":
        indices, _ = retrieve_sbert(
            queries[text_col], corpus[text_col], model_name=model_name, top_k=top_k
        )
    elif method == "tfidf":
        vectorizer, matrix = build_tfidf_index(corpus[text_col])
        indices = retrieve_tfidf(queries[text_col], matrix, vectorizer, top_k=top_k)
    else:
        raise ValueError(f"unknown method: {method}")

    hits = build_hit_matrix(queries[answer_col], corpus[answer_col])
    results = recall_at_k(indices, hits, ks=(1, 3, 5, 10))
    results["mrr"] = mean_reciprocal_rank(indices, hits)
    results.update({"method": method, "n_queries": len(queries), "n_corpus": len(corpus)})
    return results


def oracle_baseline(test_df: pd.DataFrame, *, answer_col: str = "answer") -> float:
    """Share of test tickets whose exact answer also appears in the test frame.

    This is a weak ceiling: dataset A's answers are close to unique per
    ticket, so exact-answer retrieval tops out around 1-2%. Use it to show
    why semantic matching is required instead of exact matching.
    """
    corpus = set(test_df[answer_col].dropna().map(lambda a: " ".join(str(a).lower().split())))
    answers = test_df[answer_col].dropna()
    if answers.empty:
        return 0.0
    matched = sum(
        1 for a in answers if " ".join(str(a).lower().split()) in corpus
    )
    return round(matched / len(answers), 4)


def exact_match_ceiling(
    train_df: pd.DataFrame, test_df: pd.DataFrame, *, answer_col: str = "answer"
) -> float:
    """Share of test answers that appear verbatim in the training corpus.

    This is the real ceiling for exact-answer retrieval: no method can find
    a gold answer that is not in the corpus at all.
    """
    corpus = set(
        train_df[answer_col].dropna().map(lambda a: " ".join(str(a).lower().split()))
    )
    answers = test_df[answer_col].dropna()
    if answers.empty:
        return 0.0
    matched = sum(1 for a in answers if " ".join(str(a).lower().split()) in corpus)
    return round(matched / len(answers), 4)


def build_semantic_hit_matrix(
    query_answers,
    corpus_answers,
    *,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    threshold: float = 0.80,
    batch_size: int = 64,
    device: str = "cpu",
) -> tuple[np.ndarray, np.ndarray]:
    """Mark corpus answers that are semantically close to each query answer.

    Exact matching cannot work on this corpus, so a hit is defined as a
    retrieved answer whose sentence embedding cosine-similarity to the gold
    answer exceeds ``threshold``.

    Returns ``(hit_matrix, similarity_matrix)``.
    """
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name, device=device)
    query_emb = model.encode(
        list(query_answers), batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    corpus_emb = model.encode(
        list(corpus_answers), batch_size=batch_size, convert_to_numpy=True,
        normalize_embeddings=True, show_progress_bar=False,
    )
    sims = query_emb @ corpus_emb.T
    return sims >= threshold, sims


def evaluate_retrieval_semantic(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    *,
    text_col: str = "text",
    answer_col: str = "answer",
    method: str = "sbert",
    top_k: int = 10,
    max_corpus: int | None = 20000,
    model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    threshold: float = 0.80,
) -> dict:
    """Retrieve answers for the test tickets and score with semantic matching."""
    corpus = train_df.dropna(subset=[answer_col]).reset_index(drop=True)
    queries = test_df.dropna(subset=[answer_col]).reset_index(drop=True)

    if max_corpus is not None and len(corpus) > max_corpus:
        corpus = corpus.sample(max_corpus, random_state=42).reset_index(drop=True)

    if method == "sbert":
        indices, _ = retrieve_sbert(
            queries[text_col], corpus[text_col], model_name=model_name, top_k=top_k
        )
    elif method == "tfidf":
        vectorizer, matrix = build_tfidf_index(corpus[text_col])
        indices = retrieve_tfidf(queries[text_col], matrix, vectorizer, top_k=top_k)
    else:
        raise ValueError(f"unknown method: {method}")

    hits, sims = build_semantic_hit_matrix(
        queries[answer_col], corpus[answer_col], model_name=model_name, threshold=threshold
    )

    results = recall_at_k(indices, hits, ks=(1, 3, 5, 10))
    results["mrr"] = mean_reciprocal_rank(indices, hits)
    results.update(
        {
            "method": method,
            "match": f"cosine>={threshold}",
            "n_queries": len(queries),
            "n_corpus": len(corpus),
            "semantic_ceiling": round(float(hits.any(axis=1).mean()), 4),
            "exact_ceiling": exact_match_ceiling(train_df, test_df, answer_col=answer_col),
        }
    )
    return results
