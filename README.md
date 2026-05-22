# Movie Recommendation System

A content-based movie recommendation system built with Python and Streamlit. The project uses the TMDB 5000 movie and credits datasets to recommend movies with similar genres, keywords, overview text, cast, and director information. The Streamlit app presents recommendations in a MovieFlix-style interface and fetches posters plus IMDb links from the OMDb API.

## Features

- Content-based recommendations using cosine similarity
- Text feature engineering from movie overview, genres, keywords, cast, and director
- Stemming with NLTK's `PorterStemmer`
- Bag-of-words vectorization with `CountVectorizer`
- Streamlit web interface
- Poster images and IMDb links fetched through OMDb
- Pre-generated pickle files for fast app startup

## Project Structure

```text
.
+-- app.py                         # Streamlit application
+-- train.py                       # Data preprocessing and model artifact generation
+-- requirements.txt               # Python dependencies
+-- README.md                      # Project documentation
+-- data/
|   +-- tmdb_5000_movies.csv       # TMDB movie metadata
|   +-- tmdb_5000_credits.csv      # TMDB cast and crew data
+-- model/
|   +-- movie_dict.pkl             # Generated movie metadata dictionary
|   +-- similarity.pkl             # Generated cosine similarity matrix
+-- notebooks/
    +-- analysis.ipynb             # Exploratory notebook
```

## How It Works

1. `train.py` loads `tmdb_5000_movies.csv` and `tmdb_5000_credits.csv`.
2. The datasets are merged on the `title` column.
3. Important features are selected: `overview`, `genres`, `keywords`, `cast`, and `crew`.
4. Cast is reduced to the top three actors, and crew is reduced to the director.
5. Text features are cleaned, combined into a single `tags` column, lowercased, and stemmed.
6. `CountVectorizer` converts the tags into numeric vectors.
7. Cosine similarity is calculated between all movie vectors.
8. The app loads the generated pickle files and returns the top five similar movies for the selected title.

## Requirements

- Python 3.9 or newer recommended
- Internet connection for fetching posters and IMDb links from OMDb

Install dependencies with:

```bash
pip install -r requirements.txt
```

## Setup

Clone or download the project, then open a terminal in the project folder.

Create and activate a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

macOS/Linux:

```bash
source venv/bin/activate
```

Install the required packages:

```bash
pip install -r requirements.txt
```

## Generate Model Files

The Streamlit app expects these files to exist:

- `model/movie_dict.pkl`
- `model/similarity.pkl`

They are already present in this project. If you need to regenerate them, run:

```bash
python train.py
```

If the `model` folder does not exist, create it first:

```bash
mkdir model
```

## Run the App

Start the Streamlit application with:

```bash
streamlit run app.py
```

Then open the local URL shown in the terminal, usually:

```text
http://localhost:8501
```

## OMDb API

`app.py` uses the OMDb API to fetch poster images and IMDb links. The current API key is defined in:

```python
API_KEY = "671468bd"
```

For a production or shared version of this project, move the API key into an environment variable or Streamlit secrets instead of keeping it directly in the source code.

## Dataset

This project uses the TMDB 5000 dataset:

- `tmdb_5000_movies.csv`
- `tmdb_5000_credits.csv`

Both files contain 4,803 movie records in this project.

## Notes

- The recommendation logic is content-based, so it does not require user ratings or viewing history.
- Model files are generated artifacts and can be recreated by running `train.py`.
- `similarity.pkl` is large because it stores a full pairwise similarity matrix.
- The app may show missing posters when OMDb does not return a valid poster for a title.

## Common Commands

```bash
# Install dependencies
pip install -r requirements.txt

# Regenerate recommendation artifacts
python train.py

# Run the web app
streamlit run app.py
```
