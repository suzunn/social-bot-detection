# Social media bot and manipulation detection

Unsupervised detection of bot accounts and coordinated campaigns in about 5 million social media posts. Built by a team during the 24-hour DataLeague Datathon 2026 final.

There were no labels. The task was to give each post or author an organicity score between 0 and 1, show where manipulation concentrates, and score unseen texts live in front of the jury with a reason for each decision.

## Data

- 5,004,813 real posts from November 2024, about 1 GB of Parquet, provided by the organisers
- Fields: text, keywords, sentiment, emotion, theme, language, platform URL, hashed author id, timestamp
- 42.9% of posts have no author id
- **Not included here.** It is competition data and contains real posts.

## Method

**Author model** (`03_author_model.ipynb`)

1. Find campaign texts: the same text posted at least 3 times by at least 2 authors.
2. Describe each of 1,597,837 authors with 11 behavioural features, such as post count, active days, language and platform diversity, duplicate ratio and campaign participation.
3. Score them with an Isolation Forest, group suspicious authors with HDBSCAN, and combine both into a `bot_score`.

**Fusion pipeline** (`04_fusion_and_inference.ipynb`)

| Layer | Signal |
|---|---|
| P1 behaviour | Isolation Forest, ECOD and rules on posting rhythm and repetition |
| P2 content | campaign keywords and near-duplicate clusters (character TF-IDF) |
| P3 network | author graph from shared texts, Louvain communities, semantic links from multilingual-e5-small |

The layers are combined into one manipulation risk. For a new text, `predict_text` returns the score, a label and the signals that fired.

## Results

There is no ground truth, so there is no accuracy to report. What the author model produced on the full dataset:

| | |
|---|---:|
| Campaign texts found | 5,319 |
| Posts carrying a campaign text | 45,982 |
| Authors who took part in a campaign | 24,211 |
| Authors labelled "bot" | 74 |
| Posts by those 74 authors | 76,327 |
| Authors labelled "suspicious" | 32,132 |

The largest campaigns were crypto promotion: near-identical posts pushing a token or an exchange listing from hundreds of accounts.

## Run it

You need your own copy of the data with the columns listed above, saved as `data/datathonFINAL.parquet`.

```bash
pip install -r requirements.txt
jupyter lab notebooks/
```

Run `01` to `03` in order for the author model. `04` is independent of them: set `RUN_FULL_REBUILD = True` in its setup cell for the first run, which builds everything under `data/` and `models/`. Notebook outputs are cleared because they showed real posts.

## Structure

```
notebooks/01_eda.ipynb                     exploration on the full dataset
notebooks/02_cleaning.ipynb                text cleaning, platform parsing, duplicate flags
notebooks/03_author_model.ipynb            author features, Isolation Forest, HDBSCAN
notebooks/04_fusion_and_inference.ipynb    three-layer pipeline and live scoring
src/utils.py                               shared helpers
```

## Limitations

- Thresholds and layer weights were set by hand and by inspecting examples.
- The XGBoost text classifier learns from the pipeline's own scores, so it can repeat its mistakes.
- A post without an author id can only be judged by its text.

## Stack

Python, Polars, PyArrow, scikit-learn, HDBSCAN, NetworkX, sentence-transformers, XGBoost, Plotly

## My role

Team lead; wrote most of the modelling code. This was a team project.

---

## Türkçe özet

DataLeague Datathon 2026 finalinde 24 saatte ekipçe geliştirilen, etiketsiz bot ve manipülasyon tespit sistemi. Yaklaşık 5 milyon gerçek gönderide yazar davranışı, tekrar eden içerik ve hesaplar arası koordinasyon birlikte değerlendiriliyor. Etiket olmadığı için doğruluk oranı yok; yazar modeli 5.319 kampanya metni buldu ve 76.327 gönderi atan 74 hesabı bot olarak işaretledi. Ekip lideriydim ve modelleme kodunun çoğunu yazdım. Yarışma verisi depoda yok.
