# Movie Review Sentiment Analysis (GloVe word embeddings + ANN)

Classifies a movie review as positive or negative.

## Data
IMDb reviews (49,582 after removing duplicates, balanced), from
https://github.com/SK7here/Movie-Review-Sentiment-Analysis

## Method
Clean text -> average of 200-d GloVe vectors (glove-wiki-gigaword-200) -> scaling -> ANN tuned with Optuna (20 trials).
Test accuracy: 84.1% on 9,917 reviews.

## Run the app
    pip install -r requirements.txt
    streamlit run app.py

    Live demo : https://movie-review-sentiment-mbspjpns7gxxcib4u7sfv9.streamlit.app/

## Retrain (Google Colab)
Upload Movie_Sentiment_Analysis.ipynb and Reviews.csv.xz, then Runtime > Run all.

## Limitation
Averaging word vectors ignores word order, so negation and sarcasm are often misread.
