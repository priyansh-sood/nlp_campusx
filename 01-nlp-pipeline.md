# End-to-End NLP Pipeline

**Course reference:** CampusX — *End to End NLP Pipeline | NLP Pipeline | Lecture 2 NLP Course*  
**Video:** https://www.youtube.com/watch?v=29qyNyNkLHs  
**Core idea:** An NLP pipeline is a sequence of stages that takes raw language data and turns it into a useful application.

---

## 1. What is an NLP pipeline?

A machine-learning model cannot usually consume raw text directly. Text must be collected, prepared, represented numerically, and then used to train or run a model.

A typical classical NLP pipeline has five broad stages:

```text
Data Acquisition
      ↓
Text Preparation
      ↓
Feature Engineering
      ↓
Modelling
      ↓
Deployment
```

This is a useful mental model, not a rigid rule. Real projects may repeat stages, use different components, or follow a different pipeline—for example, modern transformer systems often use tokenizers and pretrained representations rather than manually designed TF-IDF features.

### Running example: product-review sentiment analysis

Suppose an online store wants to classify customer reviews as positive or negative.

- Input: “The delivery was quick, but the product quality was poor.”
- Output: Negative (or a more detailed sentiment label).

Each pipeline stage contributes to building this application.

---

## 2. Data acquisition

**Goal:** Obtain enough relevant text data for the task.

### 2.1 Data already available

Data may already exist:
- In local files such as CSV, JSON, or text files.
- In an organisation's internal database.
- In logs or an existing application.

If the data is held by another team, coordinate with the data-engineering or database team to understand how to access it.

### 2.2 Not enough data: data augmentation

When the available dataset is too small, augmentation can create additional training examples by transforming existing text.

Common examples:

1. **Synonym replacement:** Replace a word with a suitable synonym while trying to preserve meaning.
2. **Random swap:** Swap the positions of selected words (sometimes described in introductory material as a bigram/word flip).
3. **Back translation:** Translate text into another language and then translate it back.

**Caution:** Augmentation can change the label or meaning. Generated examples should be checked, especially for sentiment, negation, names, and domain-specific language.

### 2.3 No suitable internal data: external sources

Possible sources include:

- **Public datasets:** Existing labelled datasets shared for research or learning.
- **Web scraping:** Extract information from web pages. Python tools such as BeautifulSoup can help parse HTML. Follow the website's terms, access rules, and applicable law.
- **APIs:** Request data from a service through its API. Python's `requests` library is commonly used to make HTTP requests.

### 2.4 Text hidden in other formats

Text may be embedded in non-text sources:

| Source | Possible extraction method |
|---|---|
| PDF | PDF text extraction |
| Scanned document or image | OCR (Optical Character Recognition) |
| Audio | Speech-to-text |
| Video | Extract audio, then use speech-to-text |

**Key distinction:** OCR extracts text from images; speech recognition converts spoken audio into text.

---

## 3. Text preparation

**Goal:** Convert raw text into a cleaner, more consistent form that is suitable for the next stage.

Text preparation is often divided into cleaning and preprocessing.

### 3.1 Text cleaning

Typical operations:
- Remove HTML tags and unwanted markup.
- Handle emojis appropriately for the task.
- Correct or flag spelling errors when necessary.
- Remove irrelevant noise.

Example:

Raw text:
```text
<b>AMAZING</b> product!!! 😊
```

A possible cleaned version:
```text
AMAZING product!!! 😊
```

Cleaning choices depend on the task. An emoji may carry important sentiment information, so removing every emoji is not always sensible.

### 3.2 Basic text preprocessing

| Technique | Meaning | Example |
|---|---|---|
| Tokenization | Split text into smaller units | `"I like NLP"` → `["I", "like", "NLP"]` |
| Lowercasing | Convert letters to lowercase | `"NLP"` → `"nlp"` |
| Stop-word removal | Remove selected common words | `"this is a book"` → `["book"]` |
| Stemming | Reduce a word to a crude stem | `"studies"` → possibly `"studi"` |
| Lemmatization | Convert a word to its dictionary base form | `"better"` → `"good"` (context-dependent) |
| Punctuation removal | Remove punctuation where appropriate | `"hello!"` → `"hello"` |
| Digit removal | Remove numbers if irrelevant | `"item123"` → `"item"` (if desired) |
| Language detection | Identify the language of text | English, Hindi, etc. |

#### Stemming vs lemmatization

- **Stemming** applies simpler chopping rules and may produce a non-dictionary stem.
- **Lemmatization** aims to return a valid dictionary form and may use linguistic information.

Example:
- Stemming: `studies → studi`
- Lemmatization: `studies → study`

### 3.3 Advanced preprocessing

The lecture also introduces linguistic analysis such as:

- **POS tagging:** Assign grammatical labels such as noun, verb, adjective, and adverb.
- **Parsing:** Analyse grammatical structure and relationships between words.
- **Coreference resolution:** Identify expressions that refer to the same entity.

Example of coreference:

“Riya bought a laptop. She uses it every day.”

A coreference system attempts to connect “She” with “Riya” and “it” with “a laptop”.

### 3.4 Important practical caution

Preprocessing is task-dependent. Do not blindly remove stop words, punctuation, numbers, or emojis. For example, removing “not” from “not good” can reverse the sentiment. Transformer models also commonly use their own tokenization schemes, so traditional preprocessing should not automatically be applied to every transformer workflow.

---

## 4. Feature engineering

**Goal:** Convert text into numerical features that a machine-learning algorithm can process.

### 4.1 Bag of Words (BoW)

BoW represents a document by counting vocabulary words. It records word occurrence or frequency, but ignores grammar and word order.

Consider three documents:

- D1: “I love NLP”
- D2: “I love machine learning”
- D3: “NLP is interesting”

Vocabulary (one possible order):

`[i, love, nlp, machine, learning, is, interesting]`

Document-term matrix:

| Document | i | love | nlp | machine | learning | is | interesting |
|---|---:|---:|---:|---:|---:|---:|---:|
| D1 | 1 | 1 | 1 | 0 | 0 | 0 | 0 |
| D2 | 1 | 1 | 0 | 1 | 1 | 0 | 0 |
| D3 | 0 | 0 | 1 | 0 | 0 | 1 | 1 |

Each row is a document; each column is a vocabulary term.

**Limitations**
- Word order is lost.
- Context and meaning are not represented directly.
- The matrix can be very sparse when the vocabulary is large.
- Synonyms are treated as unrelated words.

### 4.2 N-grams

An n-gram is a contiguous sequence of (n) tokens.

For “I love machine learning”:

- Unigrams: “I”, “love”, “machine”, “learning”
- Bigrams: “I love”, “love machine”, “machine learning”
- Trigrams: “I love machine”, “love machine learning”

N-grams preserve some local word order. They can capture phrases such as “not good”, but larger n-grams increase the number of possible features and can make the representation sparse.

### 4.3 TF-IDF

TF-IDF gives a word a higher weight when it is frequent in a particular document but relatively uncommon across the collection of documents.

[
operatorname{TF}(t,d)=
rac{	ext{count of term }t	ext{ in document }d}
{	ext{total number of terms in }d}
]

A commonly used smoothed inverse document frequency (as in scikit-learn's default formulation) is:

[
operatorname{IDF}(t)=
logleft(rac{1+N}{1+operatorname{DF}(t)}ight)+1
]

Where:
- (N) = total number of documents.
- (operatorname{DF}(t)) = number of documents containing term (t).

[
operatorname{TF	ext{-}IDF}(t,d)=
operatorname{TF}(t,d)	imesoperatorname{IDF}(t)
]

**Intuition:** A word appearing in almost every document is less useful for distinguishing documents. A word that is frequent in one document but rare in the collection can be more informative.

### 4.4 Word embeddings

Word embeddings represent words as dense numerical vectors. Unlike basic BoW vectors, embeddings can encode semantic and syntactic relationships.

Examples introduced in NLP:
- Word2Vec
- GloVe
- FastText

The broad intuition is that words used in similar contexts can receive similar vector representations.

### 4.5 Basic scikit-learn example

```python
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer

documents = [
    "I love NLP",
    "I love machine learning",
    "NLP is interesting"
]

# Bag of Words
bow = CountVectorizer()
X_bow = bow.fit_transform(documents)

print(bow.get_feature_names_out())
print(X_bow.toarray())

# TF-IDF
tfidf = TfidfVectorizer()
X_tfidf = tfidf.fit_transform(documents)

print(tfidf.get_feature_names_out())
print(X_tfidf.toarray())
```

Use `fit_transform` on training text to learn the vocabulary/weights and transform validation or test text with the already-fitted vectorizer. Fitting separately on test data causes data leakage.

---

## 5. Modelling

**Goal:** Use the numerical representation (or a model's own text representation) to make predictions.

The lecture discusses four broad approaches.

### 5.1 Heuristic-based approach

A heuristic is a manually designed rule.

Example sentiment rule:
- If a review contains a word from a positive-word list, predict positive.
- If it contains a word from a negative-word list, predict negative.

**Limitation:** Rules do not reliably understand context. “The product is not good” contains “good”, but its sentiment is negative.

### 5.2 Machine-learning approach

A machine-learning model learns patterns from labelled examples rather than relying entirely on hand-written rules.

A classical NLP workflow might be:

`Text → TF-IDF/BoW → ML classifier → Prediction`

Algorithms include:
- Naive Bayes
- Logistic Regression
- Support Vector Machine (SVM)
- Decision Tree

### 5.3 Deep-learning approach

Deep-learning models learn more complex representations and patterns from data.

Architectures relevant to NLP include:
- RNN
- LSTM
- GRU
- Transformers

Pretrained models can also be fine-tuned for a specific task. The best choice depends on the task, data, compute, latency, and performance requirements.

### 5.4 Cloud/API-based approach

Instead of training and hosting a model yourself, you can call a managed NLP service through an API. Examples include cloud services for sentiment analysis, entity recognition, and language detection.

This can reduce infrastructure and model-maintenance work, but introduces considerations such as cost, privacy, latency, vendor dependence, and service limits.

### 5.5 Choosing an approach

A useful high-level guide:

| Situation | Possible starting point |
|---|---|
| Very simple, stable rules | Heuristics |
| Labelled data and a classical feature representation | Machine learning |
| Complex patterns or suitable pretrained neural models | Deep learning |
| Need a managed capability without operating the model | Cloud NLP API |

This is guidance, not a strict law. A pretrained model may work well even when the task-specific dataset is relatively small.

---

## 6. Model evaluation

A model should be evaluated before and after deployment.

### 6.1 Intrinsic evaluation

Intrinsic evaluation measures the model using technical metrics on an evaluation dataset.

For classification, common metrics include:
- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix

For language modelling, perplexity is one commonly used metric.

Metric choice depends on the task. For example, accuracy can be misleading when classes are highly imbalanced.

### 6.2 Extrinsic evaluation

Extrinsic evaluation measures whether the model improves the real-world system or user experience.

Example: A keyboard's next-word prediction model may have good offline accuracy, but the product team should also examine whether users accept its suggestions or whether it improves typing efficiency.

**Difference to remember:**
- Intrinsic: How well does the model score on a technical evaluation?
- Extrinsic: How useful is the model in its actual application?

---

## 7. Deployment

**Goal:** Make the model available to the application or users.

The lecture's deployment discussion can be organised into three activities.

### 7.1 Deploy

Choose how the model will be used in the product.

Examples:
- Integrate a spam classifier into an email system.
- Expose a chatbot through a website, messaging platform, or mobile application.
- Serve predictions through an API used by another application.

The serving method should fit the product and its users.

### 7.2 Monitor

Deployment is not the end of the project. Track performance and behaviour over time.

For example, a sentiment classifier may become less reliable when users adopt new slang or discuss new products.

Monitoring can include:
- Prediction and error trends.
- Data changes and unusual inputs.
- Latency, availability, and system failures.
- Evaluation metrics when fresh labelled data becomes available.

### 7.3 Update the model

When data or requirements change, update the model and redeploy it.

Two broad strategies:

- **Online/incremental learning:** Update the model as new data arrives, where the algorithm and application support it.
- **Full retraining:** Train a new model on an updated dataset and deploy the new version after evaluation.

---

## 8. End-to-end recap

| Stage | Main question | Output |
|---|---|---|
| Data acquisition | Where will relevant text come from? | Raw text dataset |
| Text preparation | How should the text be cleaned and processed? | Prepared text |
| Feature engineering | How do we represent text numerically? | Numerical features |
| Modelling | How will predictions be made? | Trained/evaluated model |
| Deployment | How will users access it and how will it be maintained? | Working application |

Remember the sequence:

**Acquire → Prepare → Represent → Model → Deploy**

Real projects are iterative: evaluation may send you back to data collection, preprocessing, or modelling.

---

## 9. Revision questions

Try answering these without looking back.

1. What are the five broad stages of a classical NLP pipeline?
2. What is the difference between web scraping and using an API?
3. How does OCR differ from speech-to-text?
4. What is the difference between stemming and lemmatization?
5. Why can removing the word “not” be harmful in sentiment analysis?
6. What information does Bag of Words lose?
7. How do bigrams differ from unigrams?
8. What is the intuition behind IDF?
9. How do word embeddings differ from one-hot/BoW-style representations?
10. Give one example each of heuristic-based, ML-based, deep-learning-based, and API-based NLP.
11. What is the difference between intrinsic and extrinsic evaluation?
12. Why is monitoring necessary after deployment?
13. How does incremental learning differ from full retraining?

## 10. Mini assignment: Quora duplicate question detection

**Problem:** Given two questions, predict whether they express the same underlying question.

Example:
- Question A: “What is the best way to learn Python?”
- Question B: “How can I learn Python effectively?”

The model should decide whether the pair is a duplicate.

Suggested project workflow:
1. Obtain a labelled question-pair dataset.
2. Inspect missing values, class balance, and duplicate records.
3. Prepare both questions carefully.
4. Build a simple baseline using engineered features or TF-IDF.
5. Train and evaluate a classifier using an appropriate validation strategy.
6. Analyse false positives and false negatives.
7. Consider a stronger semantic approach, such as sentence embeddings or a pretrained transformer.
8. Package the model behind a simple interface or API.

**Important:** Split the data before fitting preprocessing/vectorization components. Avoid leakage between training and evaluation data.

---

*Notes status: Lecture 2 — End-to-End NLP Pipeline. Course-aligned material with independently written explanations and practical clarifications.*
