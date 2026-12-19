# Text Preprocessing — CampusX NLP Course, Lecture 3

> Companion notes for CampusX's **Text Preprocessing | NLP Course Lecture 3**. Examples are illustrative and may differ from the instructor's exact code.

Video: https://www.youtube.com/watch?v=6C0sLtw5ctc

## 1. What is text preprocessing?

Text preprocessing converts raw, inconsistent text into a form suitable for downstream NLP tasks. It may involve cleaning, normalization, tokenization, and reducing unwanted variation.

Example:

```text
Raw:     "I LOVED this movie!!! <br> Visit https://example.com 😍"
Cleaned: "i loved this movie"
```

There is no universal preprocessing pipeline. Keep information that may be useful for the task. Negation matters in sentiment analysis, and URLs may matter in spam detection.

## 2. Lowercasing

Convert text to lowercase to normalize capitalization variants and reduce vocabulary size.

```python
text = "I LOVE Machine Learning"
text = text.lower()
print(text)  # i love machine learning
```

**Limitation:** Case can carry meaning: `US` and `us` are different; capitalization can also help Named Entity Recognition. Lowercase only when appropriate.

## 3. HTML tag removal

Web-scraped text may contain markup such as `<p>`, `<b>`, and `<br>`.

For simple examples, a regular expression can remove tags:

```python
import re

text = "<p>This movie is <b>amazing</b></p>"
clean_text = re.sub(r"<.*?>", "", text)
print(clean_text)  # This movie is amazing
```

This is a simple demonstration, not a robust HTML parser. For complicated or malformed HTML, use an HTML parser such as BeautifulSoup.

## 4. URL removal or normalization

URLs may be irrelevant noise in some tasks, but useful signals in others (for example, spam detection). Instead of always deleting them, consider replacing them with a marker such as `[URL]`.

```python
import re

text = "Visit https://example.com or www.example.org"
clean_text = re.sub(r"https?://\S+|www\.\S+", "[URL]", text)
print(clean_text)
```

## 5. Punctuation removal

Punctuation can create unwanted feature variations in some bag-of-words workflows.

```python
import string

text = "Hello!!! How are you???"
for char in string.punctuation:
    text = text.replace(char, "")
print(text)  # Hello How are you
```

**Caution:** Punctuation may carry meaning or sentiment (e.g. repeated exclamation marks), and punctuation can distinguish sentences. Do not remove it automatically for every task.

## 6. Chat-word treatment

Informal messages contain abbreviations and slang. A custom mapping can normalize known forms.

```python
chat_words = {
    "u": "you",
    "gr8": "great",
    "b4": "before",
    "thx": "thanks"
}

text = "thx u gr8 friend"
words = text.split()
normalized = [chat_words.get(word, word) for word in words]
print(" ".join(normalized))  # thanks you great friend
```

Context matters: `ur` may mean “your” or “you're”, so blind replacement can change the intended meaning.

## 7. Spelling correction

Spelling correction attempts to fix typographical errors.

Common ideas:
- **Dictionary-based correction:** compare a token with valid dictionary entries.
- **Edit distance:** minimum number of insertions, deletions, and substitutions needed to transform one string into another.
- **Context/probability-based correction:** choose a likely correction using surrounding words or language probabilities.

Example: `speling → spelling` requires one insertion.

A library example using TextBlob:

```python
from textblob import TextBlob

text = "I realy like this movi"
print(str(TextBlob(text).correct()))
```

Automated correction can damage names, slang, product names, and technical vocabulary. Review whether it is appropriate for the dataset.

## 8. Stopword removal

Stopwords are frequent words that may contribute little to some tasks, such as articles and prepositions. A stopword list is language- and library-dependent.

```python
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize

nltk.download("stopwords")
nltk.download("punkt_tab")

text = "This is a very good movie"
stop_words = set(stopwords.words("english"))
tokens = word_tokenize(text)

filtered = [word for word in tokens if word.lower() not in stop_words]
print(filtered)
```

**Important:** Do not blindly remove negation words. Removing `not` from “This movie is not good” can reverse the sentiment. Stopword removal is task-dependent and may be unnecessary for some modern neural models.

## 9. Emoji handling

Emojis can carry sentiment and emotion. Depending on the task, remove them, preserve them, or convert them to text descriptions.

```python
import emoji

text = "I love NLP ❤️"
print(emoji.demojize(text))  # I love NLP :red_heart:
```

Install with `pip install emoji`.

Preserving or converting emojis can be useful for sentiment analysis, emotion detection, and social-media analysis.

## 10. Tokenization

Tokenization splits text into units called **tokens**. A token may be a sentence, word, subword, or character.

### Sentence tokenization

```python
from nltk.tokenize import sent_tokenize

text = "I love NLP. It is interesting."
print(sent_tokenize(text))
```

### Word tokenization

```python
from nltk.tokenize import word_tokenize

text = "I love Natural Language Processing."
print(word_tokenize(text))
```

Punctuation may be emitted as separate tokens.

### Character tokenization

```python
text = "NLP"
print(list(text))  # ['N', 'L', 'P']
```

### Subword tokenization

Subword methods split words into smaller units. This helps models handle rare or previously unseen words without requiring every possible word to be in the vocabulary.

Examples:
- **BPE (Byte Pair Encoding):** iteratively merges frequent adjacent symbol pairs.
- **WordPiece:** used by BERT-style tokenizers.
- **Unigram:** selects subword units using a probabilistic model.
- **SentencePiece:** a tokenizer framework that supports methods such as BPE and Unigram.

Illustrative segmentation: `playing → play + ing`. Actual segmentation depends on the trained tokenizer vocabulary.

## 11. Stemming

Stemming reduces related word forms to a stem, often by applying rule-based affix removal. The result need not be a valid dictionary word.

Examples:
- `playing → play`
- `played → play`
- `studies → studi` (possible stem)

NLTK example:

```python
from nltk.stem import PorterStemmer

stemmer = PorterStemmer()
words = ["playing", "played", "plays", "studies"]

for word in words:
    print(word, "->", stemmer.stem(word))
```

Stemming is generally fast, but it can produce stems that are not meaningful words.

## 12. Lemmatization

Lemmatization maps an inflected word to its dictionary base form, called a **lemma**. It uses lexical and linguistic information; part-of-speech information can matter.

Examples:
- `studies → study`
- `better → good` when identified as an adjective
- `running → run`

NLTK example:

```python
import nltk
from nltk.stem import WordNetLemmatizer

nltk.download("wordnet")
nltk.download("omw-1.4")

lemmatizer = WordNetLemmatizer()
print(lemmatizer.lemmatize("studies"))
print(lemmatizer.lemmatize("better", pos="a"))
```

Without the correct part of speech, a lemmatizer may not return the intended lemma.

### Stemming vs. lemmatization

| Stemming | Lemmatization |
|---|---|
| Usually rule-based affix removal | Uses vocabulary and linguistic information |
| Often faster | Often more computationally involved |
| May produce a non-word stem | Aims to produce a valid lemma |
| Less linguistically informed | More linguistically informed |

Use stemming when approximate normalization and speed are sufficient; use lemmatization when meaningful base forms matter.

## 13. Choosing a preprocessing pipeline

Do not apply every operation mechanically. Choose based on the downstream task:

| Task | Consider preserving |
|---|---|
| Sentiment analysis | Negation, emojis, intensifiers, sometimes punctuation |
| Spam detection | URLs, unusual punctuation, repeated characters |
| Named Entity Recognition | Capitalization and entity spelling |
| Topic/document classification | Task-relevant words; evaluate whether stopword removal helps |
| Transformer-based NLP | The model's own tokenizer and expected input format |

A practical pipeline should be tested by comparing downstream validation performance, not just by how clean the text looks.

## 14. Lecture assignment: movie descriptions

The assignment discussed in this lecture uses movie information/descriptions as text data. A useful formulation is to prepare movie overviews and their genre labels for a text-classification task.

Suggested fields:
- `title`: movie title
- `overview`: movie description
- `genre`: genre label(s)

Basic workflow:
1. Collect movie metadata and descriptions (the lecture points to TMDB/API-based data collection).
2. Inspect missing and duplicate records.
3. Decide whether the target is **multiclass** (one label per movie) or **multilabel** (a movie can have several genres).
4. Clean and normalize the overview text using task-appropriate preprocessing.
5. Keep labels aligned with the corresponding descriptions.
6. Save the processed dataset for the next stage: text representation and modelling.

Illustrative example:

```text
Original: "A young detective investigates a mysterious murder in London!"
Processed: "young detective investigates mysterious murder london"
```

The processed text can later be converted into numerical features (for example, Bag of Words or TF-IDF) before training a classifier.

## 15. Revision questions

1. Why is lowercasing not always suitable for Named Entity Recognition?
2. Why might replacing a URL with `[URL]` be better than deleting it for spam detection?
3. What are the three basic edit operations in edit distance?
4. Why can stopword removal damage sentiment classification?
5. What is the difference between sentence, word, character, and subword tokenization?
6. Why can subword tokenization handle rare words better than word-level tokenization?
7. Why can stemming produce a non-dictionary word?
8. How does lemmatization differ from stemming?
9. What is the difference between multiclass and multilabel genre classification?
10. Why should preprocessing be evaluated on downstream task performance?

## Key takeaways

- Text preprocessing prepares raw text for downstream NLP tasks.
- Cleaning choices are task-dependent; removing information can hurt performance.
- Tokenization splits text into tokens; subword tokenization is widely used in modern language models.
- Stemming produces stems; lemmatization aims to produce valid base forms.
- The movie-description assignment connects preprocessing to a practical text-classification workflow.
