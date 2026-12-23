# 🎬 Movie Review Sentiment Analysis

An end-to-end NLP project that classifies movie reviews as **positive** or **negative** using pretrained GloVe word embeddings and an Artificial Neural Network, deployed as a Streamlit web app.

**Live app:** (https://movie-review-sentiment-mbspjpns7gxxcib4u7sfv9.streamlit.app/)

---

## 📌 Overview

Reading thousands of reviews by hand is slow. This project predicts the sentiment of a review automatically and shows the model's confidence.

## 📊 Dataset

| Property | Value |
|---|---|
| Source | [IMDb movie reviews](https://github.com/SK7here/Movie-Review-Sentiment-Analysis) |
| Reviews after removing duplicates | 49,582 |
| Classes | Positive, negative (balanced) |
| File | `Reviews.csv.xz` |

## ⚙️ Methodology

```
Raw review → Text cleaning → GloVe vectors (200-d) → Mean pooling → Standard scaling → ANN → Sentiment
```

1. **Text cleaning:** lowercasing, removal of HTML breaks, links and symbols, and handling of negations.
2. **Embeddings:** pretrained `glove-wiki-gigaword-200` vectors, averaged into one vector per review.
3. **Data split:** stratified training, validation and test sets.
4. **Tuning:** Optuna search over layers, units, dropout, regularization, optimizer, learning rate and batch size (20 trials).
5. **Training:** batch normalization, dropout, early stopping and learning-rate reduction.

## 📈 Results

| Metric (9,917 test reviews) | Score |
|---|---|
| Accuracy | **84.1%** |
| F1-score (negative) | 0.84 |
| F1-score (positive) | 0.84 |

## 🛠️ Tech Stack

Python · TensorFlow/Keras · scikit-learn · Gensim · Optuna · pandas · NumPy · Matplotlib · Streamlit

## 📁 Project Structure

```
├── app.py                           # Streamlit web app
├── Movie_Sentiment_Analysis.ipynb   # Training and evaluation
├── sentiment_model.keras            # Trained model
├── scaler.pkl                       # Feature scaler
├── label_encoder.pkl                # Class labels
├── embedding_lookup.pkl             # Word vectors used by the app
├── Reviews.csv.xz                   # Dataset
├── requirements.txt                 # Dependencies
└── README.md
```

## 🚀 Getting Started

### Run the app locally

Requires Python 3.13.

```bash
git clone https://github.com/<your-username>/movie-review-sentiment.git
cd movie-review-sentiment
pip install -r requirements.txt
streamlit run app.py
```

### Retrain the model (Google Colab)

1. Upload `Movie_Sentiment_Analysis.ipynb`.
2. Upload `Reviews.csv.xz` to the Files panel.
3. Select **Runtime → Run all**.

## ⚠️ Limitations

- Averaging word vectors ignores word order, so negation and sarcasm may be misread.
- The model is trained only on English movie reviews.
- A high confidence score does not guarantee a correct prediction.

## 🔮 Future Improvements

- Use sequence models such as LSTM or BiLSTM.
- Fine-tune a transformer such as BERT.
- Add a neutral class using a suitably labelled dataset.

## 👤 Author

**Paruchuri Meghana**
