import streamlit as st
import pickle
import pandas as pd
import requests

# =========================
# PAGE CONFIG
# =========================

st.set_page_config(
    page_title="MovieFlix AI",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# =========================
# CUSTOM CSS
# =========================

st.markdown("""
<style>

/* Main Background */
.stApp {
    background-color: #0f1117;
    color: white;
}

/* Hide Streamlit Branding */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Title */
.main-title {
    font-size: 60px;
    font-weight: bold;
    text-align: center;
    color: #E50914;
    margin-top: 10px;
}

.subtitle {
    text-align: center;
    font-size: 20px;
    color: #bbbbbb;
    margin-bottom: 40px;
}

/* Selectbox */
.stSelectbox div[data-baseweb="select"] {
    background-color: #1c1f26;
    border-radius: 10px;
}

/* Button */
.stButton>button {
    width: 100%;
    background: linear-gradient(90deg, #E50914, #ff4b2b);
    color: white;
    border: none;
    border-radius: 12px;
    height: 3em;
    font-size: 18px;
    font-weight: bold;
    transition: 0.3s;
}

.stButton>button:hover {
    transform: scale(1.03);
    background: linear-gradient(90deg, #ff4b2b, #E50914);
}

/* Movie Cards */
.movie-card {
    background-color: #1c1f26;
    padding: 15px;
    border-radius: 15px;
    text-align: center;
    transition: 0.3s;
    height: 100%;
}

.movie-card:hover {
    transform: translateY(-10px);
    box-shadow: 0px 4px 20px rgba(229,9,20,0.5);
}

/* Movie Title */
.movie-title {
    font-size: 18px;
    font-weight: bold;
    margin-top: 10px;
    color: white;
}

/* IMDb Button */
.imdb-btn {
    display: inline-block;
    margin-top: 10px;
    padding: 8px 15px;
    border-radius: 8px;
    background-color: #E50914;
    color: white !important;
    text-decoration: none;
    font-weight: bold;
}

.imdb-btn:hover {
    background-color: #ff4b2b;
}

</style>
""", unsafe_allow_html=True)

# =========================
# LOAD DATA
# =========================

movies_dict = pickle.load(open('model/movie_dict.pkl', 'rb'))
movies = pd.DataFrame(movies_dict)

similarity = pickle.load(open('model/similarity.pkl', 'rb'))

# =========================
# OMDB API KEY
# =========================

API_KEY = "671468bd"

# =========================
# FETCH POSTER + LINK
# =========================

def fetch_poster(movie_title):

    url = f"http://www.omdbapi.com/?t={movie_title}&apikey={API_KEY}"

    try:

        response = requests.get(url, timeout=5)

        data = response.json()

        poster = data.get('Poster')

        imdb_id = data.get('imdbID')

        if poster and poster != "N/A":

            movie_link = f"https://www.imdb.com/title/{imdb_id}/"

            return poster, movie_link

        return None, None

    except:
        return None, None

# =========================
# RECOMMEND FUNCTION
# =========================

def recommend(movie):

    movie_index = movies[movies['title'] == movie].index[0]

    distances = similarity[movie_index]

    movies_list = sorted(
        list(enumerate(distances)),
        reverse=True,
        key=lambda x: x[1]
    )[1:6]

    recommended_movies = []
    recommended_posters = []
    recommended_links = []

    for i in movies_list:

        movie_title = movies.iloc[i[0]].title

        poster, link = fetch_poster(movie_title)

        recommended_movies.append(movie_title)

        recommended_posters.append(poster)

        recommended_links.append(link)

    return recommended_movies, recommended_posters, recommended_links

# =========================
# HERO SECTION
# =========================

st.markdown(
    '<div class="main-title">🎬 MovieFlix AI</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Powered Movie Recommendation System</div>',
    unsafe_allow_html=True
)

# =========================
# SELECT MOVIE
# =========================

selected_movie_name = st.selectbox(
    "Choose Your Favorite Movie",
    movies['title'].values
)

# =========================
# BUTTON
# =========================

if st.button("✨ Recommend Movies"):

    with st.spinner("Finding perfect movies for you..."):

        names, posters, links = recommend(selected_movie_name)

    st.markdown("## Recommended For You 🍿")

    cols = st.columns(5)

    for idx, col in enumerate(cols):

        with col:

            st.markdown('<div class="movie-card">', unsafe_allow_html=True)

            if posters[idx]:
                st.image(posters[idx], width="stretch")

            st.markdown(
                f'<div class="movie-title">{names[idx]}</div>',
                unsafe_allow_html=True
            )

            if links[idx]:
                st.markdown(
                    f'<a class="imdb-btn" href="{links[idx]}" target="_blank">Open IMDb</a>',
                    unsafe_allow_html=True
                )

            st.markdown('</div>', unsafe_allow_html=True)