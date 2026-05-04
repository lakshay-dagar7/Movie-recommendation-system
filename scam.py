import pandas as pd
import numpy as np
import pickle
import ast
import re

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

import nltk
nltk.download('stopwords')
nltk.download('wordnet')

print("Loading dataset...")

df = pd.read_csv("movies_metadata.csv")

# -----------------------------
# Select required columns
# -----------------------------
df = df[['title','overview','genres','tagline','vote_average','popularity']]

# remove duplicates
df = df.drop_duplicates().reset_index(drop=True)

# -----------------------------
# Handle missing values
# -----------------------------
df = df.dropna(subset=['title'])

df['overview'] = df['overview'].fillna('')
df['tagline'] = df['tagline'].fillna('')

# -----------------------------
# Convert genres
# -----------------------------
def convert_genres(x):
    try:
        genres = ast.literal_eval(x)
        return " ".join([i['name'] for i in genres])
    except:
        return ""

df['genres'] = df['genres'].apply(convert_genres)

# -----------------------------
# Create tags column
# -----------------------------
df['tags'] = df['overview'] + " " + df['genres'] + " " + df['tagline']

# -----------------------------
# NLP preprocessing
# -----------------------------
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def preprocess_text(text):

    text = str(text).lower()

    text = re.sub(r'[^a-zA-Z\s]', '', text)

    words = text.split()

    words = [w for w in words if w not in stop_words]

    words = [lemmatizer.lemmatize(w) for w in words]

    return " ".join(words)

print("Preprocessing text...")

df['tags'] = df['tags'].apply(preprocess_text)

# -----------------------------
# TF-IDF Vectorization
# -----------------------------
print("Vectorizing text...")

tfidf = TfidfVectorizer(
    max_features=50000,
    ngram_range=(1,2),
    stop_words='english'
)

tfidf_matrix = tfidf.fit_transform(df['tags'])

# -----------------------------
# Create indices
# -----------------------------
indices = pd.Series(df.index, index=df['title']).drop_duplicates()

# -----------------------------
# Save files
# -----------------------------
print("Saving pickle files...")

df.to_pickle("df.pkl")

with open("tfidf.pkl","wb") as f:
    pickle.dump(tfidf,f)

with open("tfidf_matrix.pkl","wb") as f:
    pickle.dump(tfidf_matrix,f)

with open("indices.pkl","wb") as f:
    pickle.dump(indices,f)

print("SUCCESS: All pickle files rebuilt!")