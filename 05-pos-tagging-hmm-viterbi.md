# POS Tagging with Hidden Markov Models and the Viterbi Algorithm

CampusX NLP course — POS Tagging study notes

**Video:** [POS Tagging | Part of Speech Tagging in NLP | Hidden Markov Models in NLP | Viterbi Algorithm in NLP](https://www.youtube.com/watch?v=269IGagoJfs)

> Scope: These notes explain POS tagging, the HMM formulation, initial/transition/emission probabilities, and Viterbi decoding. The numerical example is independently constructed for learning; it is not presented as Nitish Sir's exact in-video example. These are study notes, not a verbatim transcript.

## 1. What is POS tagging?

**Part-of-Speech (POS) tagging** assigns a grammatical category to each word in a sentence.

Example:

| Word | POS tag | Meaning |
|---|---|---|
| The | DT | Determiner |
| students | NNS | Plural noun |
| study | VBP | Verb, non-3rd-person singular present |
| NLP | NNP | Proper noun, singular |

A word's grammatical role depends on its context:

- I book a ticket. — book is a verb.
- I read a book. — book is a noun.

Therefore, POS tagging is a **context-dependent sequence-labelling task**: the input is a sequence of words, and the output is a sequence of POS tags.

## 2. Why use a probabilistic model?

A word can have more than one possible POS tag. Looking at the word alone may not be enough.

The surrounding words and the likely order of grammatical tags provide useful evidence. A probabilistic model can combine:

1. How likely a tag is at the beginning of a sentence.
2. How likely one tag is to follow another.
3. How likely a word is when a particular tag is assigned to it.

A Hidden Markov Model (HMM) represents these relationships.

## 3. HMM for POS tagging

An HMM is a probabilistic sequence model with:

- **Observations:** the words we can see.
- **Hidden states:** the POS tags we want to infer.

Example:

| Hidden POS tags | DT | NNS | VBP | NNP |
|---|---|---|---|---|
| Observed words | The | students | study | NLP |

The tags are called *hidden* because, at prediction time, the model receives the words but does not know their correct tags.

### Markov assumption

A first-order HMM assumes that the current hidden state depends only on the immediately preceding hidden state:

\[
P(t_i \mid t_1,\ldots,t_{i-1}) \approx P(t_i \mid t_{i-1})
\]

This is a simplifying modelling assumption. Natural-language context can extend beyond the previous tag, but the assumption makes the sequence model manageable.

## 4. The three probability components

### 4.1 Initial probability

The probability that a sentence begins with a particular tag:

\[
P(t_1)
\]

For example, P(DT) = 0.30 would mean that 30% of sentence starts in the training data have the tag DT, under the chosen counting setup.

### 4.2 Transition probability

The probability of the current tag given the previous tag:

\[
P(t_i \mid t_{i-1})
\]

Example:

\[
P(NN \mid DT)=0.8
\]

This says that, in the model, a noun follows a determiner with probability 0.8.

A maximum-likelihood estimate from tagged training data is:

\[
P(B\mid A)=
\frac{\text{Count}(A\rightarrow B)}
{\text{Count}(A\text{ as a previous tag})}
\]

For each previous tag, its outgoing transition probabilities should sum to 1, including any explicit sentence-ending state if the model uses one.

### 4.3 Emission probability

The probability of observing a word given its POS tag:

\[
P(w_i \mid t_i)
\]

Example:

\[
P(book\mid NN)=0.1
\]

This says that, among the words emitted by the NN state in this illustrative model, book has probability 0.1.

A maximum-likelihood estimate is:

\[
P(w\mid T)=
\frac{\text{Count}(T\text{ emits }w)}
{\text{Count}(T)}
\]

For each tag, its emission probabilities over the model's vocabulary should sum to 1.

### Quick distinction

| Probability | Question it answers |
|---|---|
| Initial | Which tag can start a sentence, and how likely is it? |
| Transition | Which tag is likely to follow the previous tag? |
| Emission | Which word is likely to be produced by this tag? |

## 5. Learning HMM probabilities from data

HMM probabilities can be estimated from an already POS-tagged corpus.

Suppose the tag DT occurs 100 times as a previous tag, and it is followed by NN 80 times:

\[
P(NN\mid DT)=\frac{80}{100}=0.8
\]

Suppose NN occurs 200 times and emits the word book 20 times:

\[
P(book\mid NN)=\frac{20}{200}=0.1
\]

The counts are collected from labelled training examples. At prediction time, the model uses the learned probabilities to infer tags for a new sentence.

### Zero-probability issue

If a transition or word-tag combination never appears in training, a raw frequency estimate can be zero. A zero factor can make an entire path probability zero.

**Smoothing** (for example, add-one/Laplace smoothing) gives unseen events a small non-zero probability. Unknown words also need a deliberate strategy, such as an unknown-word category, suffix/shape features, or a smoothed emission model.

## 6. Scoring a complete tag sequence

Let:

- \(W=(w_1,w_2,\ldots,w_n)\) be the observed words.
- \(T=(t_1,t_2,\ldots,t_n)\) be a candidate POS-tag sequence.

Under the first-order HMM assumptions, the joint probability is:

\[
P(W,T)=P(t_1)P(w_1\mid t_1)
\prod_{i=2}^{n}
P(t_i\mid t_{i-1})P(w_i\mid t_i)
\]

The decoding goal is to find:

\[
T^*=\arg\max_T P(W,T)
\]

In plain language: among all possible POS-tag sequences, choose the one with the highest probability of producing the observed sentence.

### Why not check every sequence?

If there are \(K\) possible tags for each of \(N\) words, there can be \(K^N\) candidate tag sequences.

That grows exponentially with sentence length. Viterbi finds the best sequence more efficiently using dynamic programming.

## 7. Viterbi algorithm

**Viterbi decoding** is a dynamic-programming algorithm that finds the most probable hidden-state sequence in an HMM.

It does not commit to one tag for the entire sentence at each step. Instead, it keeps the best path ending in **each possible current tag**.

### Recurrence

Let \(V_i(t)\) be the highest probability of any path that explains the first \(i\) words and ends in tag \(t\) at position \(i\).

Initialization:

\[
V_1(t)=P(t)P(w_1\mid t)
\]

Recurrence for positions \(i>1\):

\[
V_i(t)=P(w_i\mid t)
\max_{t'}
\left[V_{i-1}(t')P(t\mid t')\right]
\]

For each current tag \(t\), also store the previous tag \(t'\) that achieved the maximum. This stored choice is the **backpointer**.

Termination:

\[
t_N^*=\arg\max_t V_N(t)
\]

Backtracking follows the stored pointers from the final tag to the first tag to recover the best complete sequence.

### Viterbi in plain language

1. Initialize scores for every possible tag of the first word.
2. Move to the next word.
3. For each possible current tag, consider every possible previous tag.
4. Keep the highest-scoring route into that current tag.
5. Store which previous tag produced that maximum.
6. Repeat for every word.
7. Select the best final tag and follow the backpointers backwards.

## 8. Worked numerical example

The following small example is constructed to demonstrate the calculations. It is not a set of probabilities taken from the CampusX video.

Sentence: **Can fish**

For simplicity, allow only two tags:

- NN = noun
- VB = verb

### Step 1 — Initial probabilities

| Tag | Initial probability |
|---|---:|
| NN | 0.6 |
| VB | 0.4 |

### Step 2 — Transition probabilities

Rows represent the previous tag; columns represent the current tag.

| Previous tag | Current NN | Current VB |
|---|---:|---:|
| NN | 0.3 | 0.7 |
| VB | 0.8 | 0.2 |

For example, \(P(NN\mid VB)=0.8\).

### Step 3 — Emission probabilities

| Word | \(P(word\mid NN)\) | \(P(word\mid VB)\) |
|---|---:|---:|
| Can | 0.1 | 0.6 |
| fish | 0.7 | 0.1 |

### Step 4 — Initialize the first word, Can

\[
V_1(NN)=P(NN)P(Can\mid NN)=0.6\times0.1=0.06
\]

\[
V_1(VB)=P(VB)P(Can\mid VB)=0.4\times0.6=0.24
\]

| First word: Can | Score |
|---|---:|
| NN | 0.06 |
| VB | 0.24 |

### Step 5 — Process the second word, fish

For the current tag NN, consider both previous tags:

\[
\begin{aligned}
\text{From NN: }&0.06\times0.3=0.018\\
\text{From VB: }&0.24\times0.8=0.192
\end{aligned}
\]

Choose the larger previous score, then multiply by the emission probability:

\[
V_2(NN)=\max(0.018,0.192)\times0.7
=0.1344
\]

The backpointer for current NN is **VB**.

For the current tag VB:

\[
\begin{aligned}
\text{From NN: }&0.06\times0.7=0.042\\
\text{From VB: }&0.24\times0.2=0.048
\end{aligned}
\]

\[
V_2(VB)=\max(0.042,0.048)\times0.1
=0.0048
\]

The backpointer for current VB is **VB**.

### Step 6 — Final scores and backtracking

| Word position | NN score | VB score |
|---|---:|---:|
| Can | 0.06 | 0.24 |
| fish | **0.1344** | 0.0048 |

The highest final score is 0.1344, ending in NN. Its backpointer is VB.

Therefore, the best path is:

\[
\boxed{Can/VB\rightarrow fish/NN}
\]

The model chooses Can as a verb and fish as a noun under the illustrative probabilities.

## 9. Why Viterbi is dynamic programming, not greedy

A greedy approach might independently choose the highest-probability tag for each word, or make one local choice and never reconsider it.

Viterbi is different:

- At each position, it evaluates all possible previous tags for each current tag.
- It keeps the best path ending in every current state.
- It delays choosing the final sequence until the last position.
- It uses backpointers to reconstruct the globally best path under the HMM model.

The dynamic-programming principle is that the best path ending in a particular current state only needs the best path to each possible previous state. A worse path ending in the same previous state can never become better later, because future transition and emission factors depend on the current state, not on the discarded earlier path.

## 10. Time and space complexity

Let:

- \(N\) = number of words.
- \(K\) = number of possible POS tags.

At each word position, each of the \(K\) current tags checks \(K\) previous tags.

Therefore:

\[
\boxed{\text{Time complexity}=O(NK^2)}
\]

Storing the score and backpointer for each position and tag takes:

\[
\boxed{\text{Space complexity}=O(NK)}
\]

This is much more efficient than enumerating all \(K^N\) complete tag sequences.

## 11. Limitations of a basic HMM POS tagger

1. **Limited history:** A first-order HMM uses only the previous tag to predict the current tag.
2. **Unknown words:** Words not seen in training need an unknown-word or smoothing strategy.
3. **Data quality:** Incorrect or insufficient POS labels affect the learned probabilities.
4. **Simplified language model:** Real grammar can depend on longer context and more complex linguistic relationships.
5. **Probability assumptions:** The model makes simplifying conditional-independence assumptions about observations and states.

## 12. Quick revision

| Concept | Remember |
|---|---|
| POS tagging | Assign a grammatical tag to each word |
| HMM | Models hidden tags and observable words probabilistically |
| Hidden states | POS tags |
| Observations | Words |
| Markov assumption | Current tag depends on the previous tag |
| Initial probability | Probability of the first tag |
| Transition probability | \(P(t_i\mid t_{i-1})\) |
| Emission probability | \(P(w_i\mid t_i)\) |
| Viterbi | Finds the most probable hidden-state sequence |
| Backpointer | Stores the previous tag that gave the best score |
| Dynamic programming | Reuses best partial solutions instead of enumerating every full path |
| Time complexity | \(O(NK^2)\) |
| Space complexity | \(O(NK)\) |

## 13. Self-check questions

Try answering these without looking at the explanations.

1. In POS tagging with HMM, what is hidden and what is observable?
2. What is the difference between \(P(NN\mid DT)\) and \(P(book\mid NN)\)?
3. Why can an unseen word cause a zero-probability problem?
4. What does the Viterbi backpointer store?
5. Why does Viterbi consider every previous tag when updating a current tag?
6. Is Viterbi greedy? Explain the difference.
7. What are the time and space complexities in terms of \(N\) words and \(K\) tags?

---

*Independently written study notes aligned to the POS-tagging/HMM/Viterbi topic. The numerical example and supplementary clarifications are for learning; these notes are not a verbatim lecture transcript.*
