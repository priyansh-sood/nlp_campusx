# Lecture 4 — Text Representation

CampusX NLP Course — Lecture 4

**Video:** [Text Representation | Bag of Words | TF-IDF | N-grams](https://www.youtube.com/watch?v=vo6gQz5lYRI)

> These notes cover the lecture material studied so far. The TF-IDF section is currently an introduction and will be expanded as the lesson continues.

## 1. Why text representation?

Machine learning models generally require numerical inputs. Text must therefore be converted into numerical features.

Challenges include variable-length documents, large vocabularies, and representing useful information in a fixed-size numerical form.

Common approaches introduced in this lecture:
- One-Hot Encoding (OHE)
- Bag of Words (BoW)
- N-grams
- TF-IDF

### Basic terminology

- **Corpus:** The complete collection of text documents.
- **Document:** One individual text unit in the corpus.
- **Vocabulary:** The set of unique terms found in the corpus.
- **Feature:** A measurable input dimension used by a model.
- **Vector:** A numerical representation of a document or word.

## 2. One-Hot Encoding

One-Hot Encoding represents each vocabulary word with a vector whose length equals the vocabulary size. Exactly one position is 1 and all other positions are 0.

Example vocabulary: `[people, watch, CampusX, write, code]`

| Word | One-hot vector |
|---|---|
| people | `[1, 0, 0, 0, 0]` |
| watch | `[0, 1, 0, 0, 0]` |
| CampusX | `[0, 0, 1, 0, 0]` |
| write | `[0, 0, 0, 1, 0]` |
| code | `[0, 0, 0, 0, 1]` |

At document level, a binary presence vector can indicate whether each vocabulary word occurs in a document.

### Limitations

1. **High dimensionality:** The vector length grows with vocabulary size.
2. **Sparsity:** Almost all entries are zero.
3. **No semantic similarity:** Different words have orthogonal vectors, even when they are synonyms.
4. **Vocabulary dependence:** New or unseen words require handling outside the existing vocabulary.

OHE represents word identity, not word meaning.

## 3. Bag of Words (BoW)

BoW represents a document by counting how many times each vocabulary term occurs. It ignores word order.

Example corpus:

- D1: `people watch CampusX`
- D2: `people people write code`
- D3: `people watch code`

Vocabulary: `[people, watch, CampusX, write, code]`

### Document-Term Matrix

| Document | people | watch | CampusX | write | code |
|---|---:|---:|---:|---:|---:|
| D1 | 1 | 1 | 1 | 0 | 0 |
| D2 | 2 | 0 | 0 | 1 | 1 |
| D3 | 1 | 1 | 0 | 0 | 1 |

- Rows represent documents.
- Columns represent vocabulary terms.
- Values represent term counts.

### Scikit-learn implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "people watch CampusX",
    "people people write code",
    "people watch code"
]

cv = CountVectorizer()
X = cv.fit_transform(corpus)

print(cv.get_feature_names_out())
print(X.toarray())
```

`fit_transform()` learns the vocabulary and creates the count matrix. For new/test documents, use `transform()` so the same learned vocabulary and feature order are retained.

### Limitations of BoW

1. **Word order is lost:** `dog bites man` and `man bites dog` have the same word counts.
2. **High dimensionality:** The number of features can become very large.
3. **Sparsity:** Most documents contain only a small fraction of the corpus vocabulary.
4. **No semantic understanding:** Related words such as `happy` and `joyful` remain separate features.
5. **Raw frequency can be misleading:** Common words may receive high counts without being especially informative.

## 4. N-grams

An N-gram is a sequence of N consecutive words.

Example: `I love machine learning`

- **Unigrams (N=1):** `I`, `love`, `machine`, `learning`
- **Bigrams (N=2):** `I love`, `love machine`, `machine learning`
- **Trigrams (N=3):** `I love machine`, `love machine learning`

For a sequence of L words, the number of N-grams is:

\[L - N + 1\]

### Why N-grams help

Compare:

- `Priyansh loves Manvi`
- `Manvi loves Priyansh`

Unigram counts are identical, but their bigrams differ:

- First sentence: `Priyansh loves`, `loves Manvi`
- Second sentence: `Manvi loves`, `loves Priyansh`

N-grams preserve some local word order and can capture short phrases such as `not good` and `machine learning`.

### Scikit-learn implementation

```python
from sklearn.feature_extraction.text import CountVectorizer

corpus = [
    "Priyansh loves Manvi",
    "Manvi loves Priyansh"
]

cv = CountVectorizer(ngram_range=(1, 2))
X = cv.fit_transform(corpus)

print(cv.get_feature_names_out())
print(X.toarray())
```

`ngram_range=(1, 2)` includes unigrams and bigrams. Other examples: `(1, 1)` for unigrams, `(2, 2)` for bigrams only, and `(1, 3)` for unigrams through trigrams.

### Disadvantages of N-grams

1. **Vocabulary explosion:** The number of possible sequences grows rapidly as N increases.
2. **Sparsity:** Many possible N-grams do not occur in a given corpus.
3. **Unseen combinations:** A test-time phrase may not have appeared during training.
4. **Limited context:** N-grams capture local order, not full sentence structure or long-distance dependencies.

## 5. TF-IDF — introduction

TF-IDF stands for **Term Frequency–Inverse Document Frequency**. It assigns a weight to a term using two ideas:

- **TF (Term Frequency):** How frequently the term occurs in a particular document.
- **IDF (Inverse Document Frequency):** How uncommon the term is across the document collection.

### IDF intuition

IDF is inversely related to document frequency:

- A term appearing in many documents has a lower IDF.
- A term appearing in very few documents has a higher IDF.

A common IDF formula is:

\[IDF(t) = \log\left(\frac{N}{DF(t)}\right)\]

Where:

- `N` = total number of documents.
- `DF(t)` = number of documents containing term `t` (not the total number of occurrences).

Thus, a word appearing ten times in one document contributes only one to its document frequency.

**Caution:** IDF measures rarity, not necessarily usefulness or semantic importance. A rare typo can also receive a high IDF.

TF-IDF combines term frequency and inverse document frequency. The detailed calculation and implementation will be added as the lecture continues.

## Revision summary

| Technique | What it represents | Main limitation |
|---|---|---|
| One-Hot Encoding | Word identity using a unique binary vector | High-dimensional; no similarity |
| Bag of Words | Document-level word counts | Ignores word order |
| N-grams | Counts of consecutive word sequences | Vocabulary growth; limited context |
| TF-IDF | Term weighting using frequency and rarity | Still does not inherently understand meaning |

## Progress

- [x] Feature extraction motivation and terminology
- [x] One-Hot Encoding
- [x] Bag of Words and Document-Term Matrix
- [x] N-grams, benefits and disadvantages
- [x] TF-IDF / IDF intuition
- [ ] Complete TF-IDF calculation and implementation
- [ ] Custom features and lecture assignment

---

*Notes are independently written study material aligned with the CampusX lecture, with supplemental explanations where useful; they are not a verbatim transcript.*