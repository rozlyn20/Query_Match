
# """TF-IDF feature extraction implemented from scratch."""

# from __future__ import annotations

# import math
# from collections import Counter
# from typing import Iterable

# import numpy as np
# from scipy.sparse import csr_matrix

# from nlp.preprocessing import Preprocessor, get_preprocessor


# class TfidfModel:
#     key = "tfidf"
#     name = "TF-IDF + Cosine"

#     def __init__(
#         self,
#         preprocessor: Preprocessor | None = None,
#         ngram_range=(1, 2),
#         min_df: int = 1,
#         max_features: int | None = None,
#     ):
#         self.pre = preprocessor or get_preprocessor()
#         self.ngram_range = ngram_range
#         self.min_df = min_df
#         self.max_features = max_features

#         self.vocabulary_ = {}
#         self.idf_ = np.array([])
#         self.vectorizer = None

#     def _get_ngrams(self, text: str) -> list[str]:
#         words = text.split()
#         features = []

#         min_n, max_n = self.ngram_range

#         for n in range(min_n, max_n + 1):
#             for i in range(len(words) - n + 1):
#                 features.append(" ".join(words[i:i + n]))

#         return features

#     def fit(self, texts) -> "TfidfModel":
#         self.fit_transform(texts)
#         return self

#     def fit_transform(self, texts):
#         processed = [self.pre(t) for t in texts]

#         if not any(p.strip() for p in processed):
#             raise ValueError(
#                 "None of the questions contain usable words after preprocessing."
#             )

#         document_counts = Counter()
#         term_counts = Counter()

#         # Count document frequency and total term frequency.
#         for text in processed:
#             features = self._get_ngrams(text)
#             counts = Counter(features)

#             document_counts.update(counts.keys())
#             term_counts.update(counts)

#         # Remove terms appearing in fewer than min_df documents.
#         valid_terms = [
#             term for term, count in document_counts.items()
#             if count >= self.min_df
#         ]

#         # Keep the most frequent features if max_features is specified.
#         if self.max_features is not None:
#             valid_terms = sorted(
#                 valid_terms,
#                 key=lambda term: (-term_counts[term], term)
#             )[:self.max_features]

#         # Assign each term a unique column index.
#         valid_terms.sort()
#         self.vocabulary_ = {
#             term: index for index, term in enumerate(valid_terms)
#         }

#         if not self.vocabulary_:
#             raise ValueError("No features found. Try reducing min_df.")

#         # IDF = log((N + 1) / (DF + 1)) + 1
#         total_documents = len(processed)

#         self.idf_ = np.array([
#             math.log(
#                 (total_documents + 1) /
#                 (document_counts[term] + 1)
#             ) + 1
#             for term in valid_terms
#         ])

#         return self._transform_processed(processed)

#     def _transform_processed(self, processed):
#         rows = []
#         cols = []
#         values = []

#         for row_index, text in enumerate(processed):
#             counts = Counter(self._get_ngrams(text))

#             row_values = []

#             for term, count in counts.items():
#                 col_index = self.vocabulary_.get(term)

#                 if col_index is None:
#                     continue

#                 # Sublinear TF = 1 + log(term frequency)
#                 tf = 1 + math.log(count)

#                 # TF-IDF = TF * IDF
#                 weight = tf * self.idf_[col_index]

#                 rows.append(row_index)
#                 cols.append(col_index)
#                 row_values.append((col_index, weight))

#             # L2 normalization of each document vector.
#             norm = math.sqrt(sum(weight ** 2 for _, weight in row_values))

#             if norm > 0:
#                 for col_index, weight in row_values:
#                     values.append(weight / norm)
#             else:
#                 # No features in this document.
#                 # No entries are added to the sparse matrix.
#                 continue

#         return csr_matrix(
#             (values, (rows, cols)),
#             shape=(len(processed), len(self.vocabulary_)),
#             dtype=np.float64
#         )

#     def encode(self, texts):
#         if not self.vocabulary_:
#             raise RuntimeError("TfidfModel must be fitted before encoding.")

#         processed = [self.pre(t) for t in texts]
#         return self._transform_processed(processed)

#     @property
#     def vocabulary_size(self) -> int:
#         return len(self.vocabulary_)

#     def get_feature_names_out(self):
#         return np.array(
#             sorted(self.vocabulary_, key=self.vocabulary_.get),
#             dtype=object
#         )

#     def explain(self, text: str, top_n: int = 10) -> list[tuple[str, float]]:
#         vec = self.encode([text])

#         if vec.nnz == 0:
#             return []

#         terms = self.get_feature_names_out()
#         row = vec.toarray().ravel()

#         order = np.argsort(-row)[:top_n]

#         return [
#             (str(terms[i]), float(row[i]))
#             for i in order if row[i] > 0
#         ]

"""Approach 1: TF-IDF (unigrams + bigrams) feature extraction."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from nlp.preprocessing import Preprocessor, get_preprocessor


class TfidfModel:
    key = "tfidf"
    name = "TF-IDF + Cosine"

    def __init__(self, preprocessor: Preprocessor | None = None,
                 ngram_range=(1, 2), min_df: int = 1, max_features: int | None = None):
        self.pre = preprocessor or get_preprocessor()
        self.ngram_range = ngram_range
        self.min_df = min_df
        self.max_features = max_features
        self.vectorizer: TfidfVectorizer | None = None

    def fit(self, texts) -> "TfidfModel":
        self.fit_transform(texts)
        return self

    def fit_transform(self, texts):
        processed = [self.pre(t) for t in texts]
        if not any(p.strip() for p in processed):
            raise ValueError("None of the questions contain usable words after preprocessing.")
        # Text is already tokenized by our Preprocessor -> split on whitespace.
        self.vectorizer = TfidfVectorizer(
            tokenizer=str.split, preprocessor=None, lowercase=False, token_pattern=None,
            ngram_range=self.ngram_range, sublinear_tf=True,
            min_df=self.min_df, max_features=self.max_features,
        )
        return self.vectorizer.fit_transform(processed)   # rows are L2-normalised

    def encode(self, texts):
        if self.vectorizer is None:
            raise RuntimeError("TfidfModel must be fitted before encoding.")
        return self.vectorizer.transform([self.pre(t) for t in texts])

    @property
    def vocabulary_size(self) -> int:
        return 0 if self.vectorizer is None else len(self.vectorizer.vocabulary_)

    def explain(self, text: str, top_n: int = 10) -> list[tuple[str, float]]:
        """Highest-weighted terms of one text (for the pipeline page)."""
        vec = self.encode([text])
        if vec.nnz == 0:
            return []
        terms = np.array(self.vectorizer.get_feature_names_out())
        row = vec.toarray().ravel()
        order = np.argsort(-row)[:top_n]
        return [(str(terms[i]), float(row[i])) for i in order if row[i] > 0]
