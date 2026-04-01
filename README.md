# 🎬 CineMatch — Hybrid Movie Recommendation System

> **Resume-worthy, production-grade recommendation system** combining Collaborative Filtering, Content-Based Filtering, and a Hybrid engine — with a Streamlit web UI, explainability, cold-start handling, and full evaluation metrics.

---

## 📸 Screenshots

```
┌─────────────────────────────────────────────────────────────┐
│  🎬 CineMatch                        👤 Alice · @alice       │
│  ─────────────────────────────────────────────────────────  │
│  Home | Recommendations | Explore | Analytics | Settings    │
│                                                             │
│  🎯 Recommendations for You          ⚙️ Settings           │
│  ─────────────────────────────────  ───────────────────     │
│  [Hybrid] Inception (2010)   98%    CF Weight: 0.6          │
│  💡 Users with similar taste...     Neighbours: 30          │
│                                                             │
│  [Content] The Dark Knight   95%    📊 Score Breakdown      │
│  💡 Similar to Memento...           CF ██░░ 0.72            │
│                                     CB ███░ 0.81            │
└─────────────────────────────────────────────────────────────┘
```

---

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                     CineMatch Architecture                       │
├──────────────────┬──────────────────────┬───────────────────────┤
│   Data Layer     │   Model Layer        │   Presentation Layer  │
│                  │                      │                       │
│  dataset/        │  CollaborativeFilter │  app.py (Streamlit)   │
│  ├ movies.csv    │  ├ item-item CF       │  ├ Home               │
│  ├ ratings.csv   │  ├ user-user CF       │  ├ Recommendations    │
│  └ users.csv     │  └ cosine similarity  │  ├ Explore            │
│                  │                      │  ├ Analytics          │
│  data_processing │  ContentBasedFilter  │  └ Settings           │
│  ├ load_data()   │  ├ TF-IDF (text)     │                       │
│  ├ clean_data()  │  ├ numeric features  │  utils.py             │
│  ├ build_ui_     │  └ genre one-hot     │  ├ metrics            │
│  │ matrix()      │                      │  ├ auth               │
│  └ build_        │  HybridRecommender   │  └ explanations       │
│    content_      │  ├ α × CF + (1-α)×CB │                       │
│    features()    │  ├ cold-start path   │  models/              │
│                  │  └ explainability    │  └ *.joblib            │
└──────────────────┴──────────────────────┴───────────────────────┘
```

### Data Flow

```
User Request
     │
     ▼
Auth Check ──► Login / Session
     │
     ▼
Has N+ ratings?
  ├── YES ──► Collaborative Filter ──┐
  │           (item-item cosine sim) │
  │                                  ▼
  │           Content-Based Filter ──► Hybrid Score
  │           (TF-IDF + genres)       α·CF + (1-α)·CB
  │                                  │
  └── NO ──► Cold-Start Path ────────┘
             (genre prefs + popularity)
                    │
                    ▼
              Ranking + Dedup
                    │
                    ▼
           Explainability Layer
           (why this was recommended)
                    │
                    ▼
            Streamlit UI Response
```

---

## ✨ Features

| Feature | Description |
|---|---|
| **User Auth** | Session-based login with hashed passwords |
| **Collaborative Filtering** | Item-item & user-user CF with mean-centred cosine similarity |
| **Content-Based Filtering** | TF-IDF on text soup + numeric features + genre one-hot |
| **Hybrid Engine** | Weighted blend with configurable α parameter |
| **Cold-Start Handling** | Genre preference + popularity fallback for new users |
| **Explainability** | Natural-language reasons for every recommendation |
| **Evaluation** | Precision@K, Recall@K, NDCG@K, F1@K |
| **EDA Dashboard** | Rating distribution, genre breakdown, heatmaps |
| **Model Persistence** | Save/load via joblib with compression |
| **Modular Codebase** | Clean separation: data, model, utils, app |

---

## 🚀 Quick Start

### Prerequisites

```bash
Python 3.10+
pip install streamlit pandas numpy scikit-learn plotly joblib streamlit-option-menu
```

### Install & Run

```bash
# 1. Clone / download the project
cd hybrid_recommender/

# 2. Generate the dataset (or use provided CSVs)
python dataset/generate_dataset.py

# 3. (Optional) Pre-train the model
python model.py

# 4. Launch the app
streamlit run app.py
```

Open http://localhost:8501 in your browser.

**Demo credentials:**
| Username | Password |
|---|---|
| demo | demo |
| alice | alice123 |
| bob | bob456 |

---

## 📁 Project Structure

```
hybrid_recommender/
│
├── app.py                 # Streamlit UI (5 pages)
├── model.py               # Recommendation algorithms
├── data_processing.py     # Data ingestion, cleaning, feature engineering
├── utils.py               # Metrics, auth, helpers, explanations
│
├── dataset/
│   ├── generate_dataset.py  # Synthetic data generator
│   ├── movies.csv           # 500 movies with metadata
│   ├── ratings.csv          # 10,000+ user-movie ratings
│   └── users.csv            # 2,000 user profiles
│
├── models/
│   └── hybrid_recommender.joblib  # Trained model (auto-generated)
│
└── README.md
```

---

## 🧪 Evaluation Metrics

The system evaluates against a held-out test set (last 20% of each user's ratings):

| Metric | Formula | What it measures |
|---|---|---|
| **Precision@K** | `|relevant ∩ top-K| / K` | Quality of recommendations |
| **Recall@K** | `|relevant ∩ top-K| / |relevant|` | Coverage of relevant items |
| **NDCG@K** | `DCG / IDCG` | Ranking quality (position matters) |
| **F1@K** | `2·P·R / (P+R)` | Balance between precision & recall |

---

## ⚙️ Configuration

Key parameters in `HybridRecommender`:

| Parameter | Default | Description |
|---|---|---|
| `alpha` | 0.6 | Weight for collaborative filtering (1-alpha → content) |
| `min_cf_ratings` | 5 | Min ratings before using CF (below = cold-start) |
| `n_neighbors` | 30 | Number of similar items/users for CF |
| `cf_mode` | "item" | "item" for item-item CF, "user" for user-user CF |

---

## 🌐 Deployment

### Streamlit Community Cloud (Free)

1. Push to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect repo → set `app.py` as entry point
4. Add `requirements.txt`:

```
streamlit>=1.32
pandas>=2.0
numpy>=1.24
scikit-learn>=1.3
plotly>=5.18
joblib>=1.3
streamlit-option-menu>=0.3
```

### Hugging Face Spaces

```yaml
# README.md front matter for HF Spaces
---
title: CineMatch Hybrid Recommender
emoji: 🎬
colorFrom: red
colorTo: blue
sdk: streamlit
sdk_version: 1.32.0
app_file: app.py
pinned: false
---
```

### Docker

```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install -r requirements.txt
EXPOSE 8501
CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```

---

## 🧠 How It Works

### 1. Collaborative Filtering (CF)
Finds patterns in user behaviour. Item-item mode computes cosine similarity between
mean-centred rating vectors. For user U and unseen item I, it aggregates ratings of
similar items the user has rated, weighted by item-item similarity.

### 2. Content-Based Filtering (CB)
Builds a rich feature vector per movie:
- TF-IDF (300 dims) on genres + director + cast + description
- Normalised numeric features: year, avg_rating, popularity, runtime
- Genre one-hot encoding (3× weighted)

Recommendations = items with highest cosine similarity to the user's liked items.

### 3. Hybrid Combination
```
score(u, i) = α × CF_score(u, i) + (1-α) × CB_score(u, i)
```
Default α = 0.6 (CF-leaning). Adjustable via UI slider.

### 4. Cold-Start Handling
When a user has fewer than `min_cf_ratings` ratings:
- Use CB on their liked items only
- Fall back to genre preference + popularity ranking for brand-new users

### 5. Explainability
Every recommendation includes a natural-language explanation:
> *"Similar to **Inception** you liked. Shares genres: Sci-Fi, Thriller. Directed by Christopher Nolan. Match score: 87%."*

---

## 🎓 Skills Demonstrated

- **Machine Learning**: Collaborative & Content-Based Filtering, cosine similarity, TF-IDF, matrix factorisation concepts
- **Software Engineering**: Modular architecture, caching, model persistence, error handling
- **Data Engineering**: Data cleaning, feature engineering, train/test splitting
- **Web Development**: Streamlit multi-page app with custom CSS
- **MLOps**: Model versioning, evaluation pipeline, deployment-ready configuration
- **UX**: Explainability, cold-start UX, interactive controls

---

## 📄 License

MIT License — free to use, modify, and distribute.

---

*Built as a portfolio project demonstrating production-grade recommender system development.*
