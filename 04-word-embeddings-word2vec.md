# Word Embeddings and Word2Vec — CBOW and Skip-gram

CampusX NLP course — Word2Vec tutorial study notes

> Scope: These notes cover the concepts explained in our study session: word embeddings, the Word2Vec objective, context windows, CBOW, and Skip-gram. The Game of Thrones coding practical is **not documented here yet**, because its actual code walkthrough has not been verified from the video.

## 1. Why do we need word embeddings?

Machine-learning models work with numerical representations, so text must be converted into numbers.

One-Hot Encoding gives every vocabulary word a separate binary vector. For a vocabulary of size V, each vector has V positions and exactly one position is 1.

This represents word identity, but it does not encode semantic similarity. For example, the one-hot vectors for *king* and *queen* are just as different as the vectors for *king* and *apple*.

### Word embeddings

A **word embedding** is a dense, lower-dimensional numerical vector learned for a word. The aim is for useful linguistic relationships to be reflected in the geometry of the vector space: words used in similar contexts can acquire similar representations.

- One-hot vectors are usually high-dimensional and sparse.
- Word embeddings are usually lower-dimensional and dense.
- Similarity is learned from data; it is not manually assigned.

## 2. What is Word2Vec?

**Word2Vec** is a method for learning word embeddings from a text corpus.

Its central idea is to use a word and its surrounding context to create a prediction task. While the model learns to make these predictions, its weight matrices learn useful vector representations.

The prediction task is the training mechanism; the learned word vectors are what we usually want to keep.

### Context and window size

A word's **context** is the set of nearby words considered around it. A context window determines how many nearby positions are considered.

Example sentence:

"The king ruled the kingdom"

If "ruled" is the target and we use one word on either side, the context is:

- Left context: "king"
- Right context: "the"

The exact context depends on the chosen window size and the target's position in the sentence.

## 3. Two Word2Vec architectures

Word2Vec is commonly trained using one of two architectures:

| Architecture | Input | Prediction target |
|---|---|---|
| CBOW (Continuous Bag of Words) | Surrounding context words | Centre/target word |
| Skip-gram | Centre/target word | Surrounding context words |

A useful memory aid:

- **CBOW:** Context → Centre word
- **Skip-gram:** Centre word → Context

## 4. CBOW — Continuous Bag of Words

### Intuition

CBOW receives the surrounding words and predicts the missing/centre word.

Example:

"The king ___ the kingdom"

The context words are "king" and "the"; the target is "ruled".

### Internal working

1. **Prepare context inputs:** Each context word is represented by a one-hot vector.
2. **Look up embeddings:** The input-to-hidden weight matrix maps each one-hot input to its learned embedding.
3. **Combine context:** The context embeddings are commonly averaged to form one combined hidden representation.
4. **Predict the target:** The hidden representation is passed through the output weights to produce scores over the vocabulary. A softmax can convert scores into a probability distribution.
5. **Calculate error and update weights:** The predicted distribution is compared with the actual target word. Backpropagation and an optimizer update the model weights.

Illustrative flow:

```text
Context words
     |
One-hot inputs
     |
Embedding lookups
     |
Average context embeddings
     |
Output scores over vocabulary
     |
Predict centre word
```

The averaging step makes the representation a **bag** of context words: their order is not explicitly preserved by this averaging operation.

### What is learned?

The embedding weights are updated during training. After training, the learned embedding matrix can be used to obtain vectors for words.

## 5. Skip-gram

### Intuition

Skip-gram reverses the prediction direction. It receives the centre word and predicts nearby context words.

Example:

"The [king] ruled the kingdom"

With a window of one word on either side:

- Input: "king"
- Context targets: "The", "ruled"

### Internal working

1. **Prepare the centre-word input:** Convert the target word into a one-hot vector.
2. **Look up its embedding:** The input-to-hidden weight matrix retrieves the centre word's dense representation.
3. **Predict context words:** The hidden representation is used to produce vocabulary scores for context-word prediction.
4. **Calculate error and update weights:** The model learns from the actual context words and updates its weights.

Illustrative flow:

```text
Centre word
     |
One-hot input
     |
Embedding lookup
     |
Output scores for context prediction
     |
Predict surrounding words
```

In the basic Skip-gram training setup, each centre-context pair can be treated as a separate prediction example. For a centre word with multiple context words, the model therefore learns from multiple context prediction targets.

## 6. CBOW vs Skip-gram

| Comparison | CBOW | Skip-gram |
|---|---|---|
| Input | Context words | Centre word |
| Output | Centre word | Context words |
| Context handling | Combines context embeddings | Learns centre-to-context predictions |
| Training speed | Generally faster | Generally slower |
| Rare words | Often less effective for rare words | Often performs better for rare words |

### When to choose each

**CBOW** is often a good choice when training efficiency matters and frequent words are the main focus.

**Skip-gram** is often preferred when learning representations for rare words is important and the extra training cost is acceptable.

These are general tendencies, not guarantees. Dataset size, preprocessing, window size, vector dimension, and training settings also affect results.

## 7. Important distinctions and common mistakes

- **Word embeddings** are the general idea; **Word2Vec** is one method for learning them.
- Word2Vec learns vectors from patterns in a corpus; it does not receive human-written dictionary definitions.
- CBOW predicts the centre word from context; Skip-gram predicts context from the centre word.
- A window size describes the nearby positions used to create context. Always state whether a value means total window width or positions on each side.
- In CBOW, averaging context embeddings loses their order in the combined representation.
- In Skip-gram, a centre word can generate several centre-context training pairs.
- The prediction model is a means of learning the embeddings; the final use is often to extract the learned vectors.

## 8. Quick revision

| Question | Short answer |
|---|---|
| What is a word embedding? | A dense numerical vector representing a word. |
| What is Word2Vec? | A method that learns word vectors using context-based prediction. |
| What does CBOW predict? | The centre word from surrounding words. |
| What does Skip-gram predict? | Surrounding words from the centre word. |
| Which is generally faster? | CBOW. |
| Which often handles rare words better? | Skip-gram. |
| What happens to CBOW context embeddings? | They are commonly averaged. |

## Progress

- [x] Motivation for word embeddings
- [x] Word2Vec intuition and context window
- [x] CBOW architecture and training intuition
- [x] Skip-gram architecture and training intuition
- [x] CBOW vs Skip-gram comparison
- [ ] Game of Thrones practical: preprocessing and training code
- [ ] Inspecting learned vectors and similar-word results

---

*Independently written study notes aligned to the concepts covered in the CampusX Word2Vec tutorial. These are not a verbatim transcript.*
