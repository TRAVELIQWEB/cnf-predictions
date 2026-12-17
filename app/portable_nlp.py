from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

import numpy as np
from scipy import sparse


_WORD_TOKEN_RE = re.compile(r"(?u)\b[\w\u0900-\u097F]+\b")


def extract_char_wb_ngrams(text: str, min_n: int, max_n: int) -> Counter[str]:
    """Match sklearn TfidfVectorizer(analyzer='char_wb', ngram_range=(min_n, max_n))."""
    counts: Counter[str] = Counter()
    for word in text.split():
        padded = f" {word} "
        wlen = len(padded)
        for n in range(min_n, max_n + 1):
            if wlen < n:
                continue
            for i in range(wlen - n + 1):
                counts[padded[i : i + n]] += 1
    return counts


def extract_word_ngrams(text: str, min_n: int = 1, max_n: int = 2) -> Counter[str]:
    tokens = _WORD_TOKEN_RE.findall(text)
    counts: Counter[str] = Counter()
    ntok = len(tokens)
    for n in range(min_n, max_n + 1):
        for i in range(ntok - n + 1):
            gram = tokens[i] if n == 1 else " ".join(tokens[i : i + n])
            counts[gram] += 1
    return counts


class PortableCharTfidfIndex:
    """Pure Python + NumPy/SciPy char_wb TF-IDF retrieval index (zero sklearn pickle objects)."""

    def __init__(
        self,
        *,
        vocab: dict[str, int],
        idf: np.ndarray,
        ngram_range: tuple[int, int],
        matrix_data: np.ndarray,
        matrix_indices: np.ndarray,
        matrix_indptr: np.ndarray,
        matrix_shape: tuple[int, int],
    ) -> None:
        self.vocab = vocab
        self.idf = np.asarray(idf, dtype=np.float32)
        self.ngram_range = ngram_range
        self.matrix_data = np.asarray(matrix_data, dtype=np.float32)
        self.matrix_indices = np.asarray(matrix_indices, dtype=np.int32)
        self.matrix_indptr = np.asarray(matrix_indptr, dtype=np.int32)
        self.matrix_shape = matrix_shape

    @classmethod
    def from_sklearn_vectorizer(
        cls,
        vectorizer: Any,
        tfidf_matrix: Any,
    ) -> "PortableCharTfidfIndex":
        csr = sparse.csr_matrix(tfidf_matrix, dtype=np.float32)
        vocab = {str(k): int(v) for k, v in vectorizer.vocabulary_.items()}
        idf = np.asarray(vectorizer.idf_, dtype=np.float32)
        return cls(
            vocab=vocab,
            idf=idf,
            ngram_range=(int(vectorizer.ngram_range[0]), int(vectorizer.ngram_range[1])),
            matrix_data=csr.data,
            matrix_indices=csr.indices.astype(np.int32, copy=False),
            matrix_indptr=csr.indptr.astype(np.int32, copy=False),
            matrix_shape=(int(csr.shape[0]), int(csr.shape[1])),
        )

    def cosine_similarities(self, query_text: str) -> np.ndarray | None:
        counts = extract_char_wb_ngrams(
            query_text, self.ngram_range[0], self.ngram_range[1]
        )
        cols: list[int] = []
        vals: list[float] = []
        vocab = self.vocab
        idf = self.idf
        norm_sq = 0.0
        for gram, tf in counts.items():
            col = vocab.get(gram)
            if col is not None:
                w = (1.0 + math.log(tf)) * float(idf[col])
                cols.append(col)
                vals.append(w)
                norm_sq += w * w

        if not cols or norm_sq <= 0.0:
            return None

        inv_norm = 1.0 / math.sqrt(norm_sq)
        q_vec = sparse.csr_matrix(
            (
                np.array([v * inv_norm for v in vals], dtype=np.float32),
                np.array(cols, dtype=np.int32),
                np.array([0, len(cols)], dtype=np.int32),
            ),
            shape=(1, self.matrix_shape[1]),
        )
        mat = sparse.csr_matrix(
            (self.matrix_data, self.matrix_indices, self.matrix_indptr),
            shape=self.matrix_shape,
        )
        return (mat @ q_vec.T).toarray().ravel()


class PortableWordCharVectorizer:
    """Pure Python + NumPy FeatureUnion(word Tfidf + char_wb Tfidf) with zero sklearn dependency."""

    def __init__(
        self,
        *,
        word_vocab: dict[str, int],
        word_idf: np.ndarray,
        word_ngram_range: tuple[int, int],
        char_vocab: dict[str, int],
        char_idf: np.ndarray,
        char_ngram_range: tuple[int, int],
    ) -> None:
        self.word_vocab = word_vocab
        self.word_idf = np.asarray(word_idf, dtype=np.float32)
        self.word_ngram_range = word_ngram_range
        self.char_vocab = char_vocab
        self.char_idf = np.asarray(char_idf, dtype=np.float32)
        self.char_ngram_range = char_ngram_range
        self.n_word = len(word_idf)
        self.n_total = self.n_word + len(char_idf)

    @classmethod
    def from_sklearn_feature_union(cls, union: Any) -> "PortableWordCharVectorizer":
        trans = dict(union.transformer_list)
        w_vec = trans["word"]
        c_vec = trans["char"]
        return cls(
            word_vocab={str(k): int(v) for k, v in w_vec.vocabulary_.items()},
            word_idf=np.asarray(w_vec.idf_, dtype=np.float32),
            word_ngram_range=(int(w_vec.ngram_range[0]), int(w_vec.ngram_range[1])),
            char_vocab={str(k): int(v) for k, v in c_vec.vocabulary_.items()},
            char_idf=np.asarray(c_vec.idf_, dtype=np.float32),
            char_ngram_range=(int(c_vec.ngram_range[0]), int(c_vec.ngram_range[1])),
        )

    def transform_one(self, norm_text: str) -> tuple[list[int], list[float]]:
        cols: list[int] = []
        vals: list[float] = []

        # Word block (L2 normalized independently, matching FeatureUnion of 2 TfidfVectorizers)
        w_counts = extract_word_ngrams(
            norm_text, self.word_ngram_range[0], self.word_ngram_range[1]
        )
        w_cols: list[int] = []
        w_vals: list[float] = []
        w_norm_sq = 0.0
        for gram, tf in w_counts.items():
            col = self.word_vocab.get(gram)
            if col is not None:
                val = (1.0 + math.log(tf)) * float(self.word_idf[col])
                w_cols.append(col)
                w_vals.append(val)
                w_norm_sq += val * val
        if w_cols and w_norm_sq > 0.0:
            inv = 1.0 / math.sqrt(w_norm_sq)
            cols.extend(w_cols)
            vals.extend(v * inv for v in w_vals)

        # Char block
        c_counts = extract_char_wb_ngrams(
            norm_text, self.char_ngram_range[0], self.char_ngram_range[1]
        )
        c_cols: list[int] = []
        c_vals: list[float] = []
        c_norm_sq = 0.0
        offset = self.n_word
        for gram, tf in c_counts.items():
            col = self.char_vocab.get(gram)
            if col is not None:
                val = (1.0 + math.log(tf)) * float(self.char_idf[col])
                c_cols.append(offset + col)
                c_vals.append(val)
                c_norm_sq += val * val
        if c_cols and c_norm_sq > 0.0:
            inv = 1.0 / math.sqrt(c_norm_sq)
            cols.extend(c_cols)
            vals.extend(v * inv for v in c_vals)

        return cols, vals


class PortableDictVectorizer:
    """Pure Python DictVectorizer lookup (zero sklearn pickle objects)."""

    def __init__(self, vocabulary: dict[str, int]) -> None:
        self.vocabulary = vocabulary

    @classmethod
    def from_sklearn(cls, dv: Any) -> "PortableDictVectorizer":
        return cls({str(k): int(v) for k, v in dv.vocabulary_.items()})

    def transform_one(self, feat_dict: dict[str, Any]) -> tuple[list[int], list[float]]:
        vocab = self.vocabulary
        cols: list[int] = []
        vals: list[float] = []
        for k, v in feat_dict.items():
            if isinstance(v, str):
                col = vocab.get(f"{k}={v}")
                if col is not None:
                    cols.append(col)
                    vals.append(1.0)
            elif isinstance(v, bool):
                if v:
                    col = vocab.get(k)
                    if col is not None:
                        cols.append(col)
                        vals.append(1.0)
            else:
                col = vocab.get(k)
                if col is not None:
                    fv = float(v)
                    if fv != 0.0:
                        cols.append(col)
                        vals.append(fv)
        return cols, vals


class PortableLinearClassifier:
    """Pure NumPy LogisticRegression inference (immune to all sklearn version changes)."""

    def __init__(
        self,
        *,
        classes: list[Any],
        coef: np.ndarray,
        intercept: np.ndarray,
    ) -> None:
        self.classes_ = list(classes)
        self.coef_ = np.asarray(coef, dtype=np.float32)
        self.intercept_ = np.asarray(intercept, dtype=np.float32)

    @classmethod
    def from_sklearn(cls, lr: Any) -> "PortableLinearClassifier":
        return cls(
            classes=[c.item() if hasattr(c, "item") else c for c in lr.classes_],
            coef=np.asarray(lr.coef_, dtype=np.float32),
            intercept=np.asarray(lr.intercept_, dtype=np.float32),
        )

    def predict_proba_sparse_one(self, cols: list[int], vals: list[float]) -> np.ndarray:
        scores = self.intercept_.astype(np.float64, copy=True)
        if cols:
            idx_arr = np.asarray(cols, dtype=np.intp)
            val_arr = np.asarray(vals, dtype=np.float64)
            scores += self.coef_[:, idx_arr] @ val_arr

        if len(self.classes_) == 2 and self.coef_.shape[0] == 1:
            z = float(np.clip(scores[0], -30.0, 30.0))
            p1 = 1.0 / (1.0 + math.exp(-z))
            return np.array([1.0 - p1, p1], dtype=np.float64)

        shifted = scores - np.max(scores)
        exp_s = np.exp(np.clip(shifted, -30.0, 0.0))
        return exp_s / np.sum(exp_s)
