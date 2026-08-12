import os
import zipfile
import urllib.request
import logging
import random
import pandas as pd
import numpy as np
import streamlit as st

def get_logger(name: str) -> logging.Logger:
    """Sets up and returns a standard logger."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        
        # Console handler
        ch = logging.StreamHandler()
        ch.setFormatter(formatter)
        logger.addHandler(ch)
    return logger

logger = get_logger("recsys_utils")

def generate_synthetic_dataset(dest_dir: str = "dataset/ml-latest-small") -> str:
    """
    Generates a realistic synthetic MovieLens small dataset.
    This serves as a robust offline fallback if the online download fails.
    """
    logger.info("Generating realistic synthetic MovieLens dataset...")
    os.makedirs(dest_dir, exist_ok=True)
    
    # 1. Movie templates (genres are realistic)
    movie_templates = [
        ("Toy Story (1995)", "Adventure|Animation|Children|Comedy|Fantasy"),
        ("Jumanji (1995)", "Adventure|Children|Fantasy"),
        ("Grumpier Old Men (1995)", "Comedy|Romance"),
        ("Waiting to Exhale (1995)", "Comedy|Drama|Romance"),
        ("Father of the Bride Part II (1995)", "Comedy"),
        ("Heat (1995)", "Action|Crime|Thriller"),
        ("Sabrina (1995)", "Comedy|Romance"),
        ("GoldenEye (1995)", "Action|Adventure|Thriller"),
        ("American President, The (1995)", "Comedy|Drama|Romance"),
        ("Dracula: Dead and Loving It (1995)", "Comedy|Horror"),
        ("Casino (1995)", "Crime|Drama"),
        ("Sense and Sensibility (1995)", "Drama|Romance"),
        ("Ace Ventura: When Nature Calls (1995)", "Comedy"),
        ("Get Shorty (1995)", "Comedy|Crime|Thriller"),
        ("Copycat (1995)", "Crime|Drama|Horror|Mystery|Thriller"),
        ("Assassins (1995)", "Action|Crime|Thriller"),
        ("Powder (1995)", "Drama|Sci-Fi"),
        ("Leaving Las Vegas (1995)", "Drama|Romance"),
        ("Othello (1995)", "Drama"),
        ("Dangerous Minds (1995)", "Drama"),
        ("Twelve Monkeys (a.k.a. 12 Monkeys) (1995)", "Mystery|Sci-Fi|Thriller"),
        ("Babe (1995)", "Children|Drama"),
        ("Dead Man Walking (1995)", "Crime|Drama"),
        ("Clueless (1995)", "Comedy|Romance"),
        ("Richard III (1995)", "Drama|War"),
        ("Seven (a.k.a. Se7en) (1995)", "Mystery|Thriller"),
        ("Usual Suspects, The (1995)", "Crime|Mystery|Thriller"),
        ("Braveheart (1995)", "Action|Drama|War"),
        ("Apollo 13 (1995)", "Adventure|Drama"),
        ("Rob Roy (1995)", "Action|Drama|Romance|War"),
        ("Batman Forever (1995)", "Action|Adventure|Comedy|Crime"),
        ("Desperado (1995)", "Action|Romance|Thriller"),
        ("Clerks (1994)", "Comedy"),
        ("Pulp Fiction (1994)", "Comedy|Crime|Drama|Thriller"),
        ("Shawshank Redemption, The (1994)", "Crime|Drama"),
        ("Forrest Gump (1994)", "Comedy|Drama|Romance|War"),
        ("Lion King, The (1994)", "Adventure|Animation|Children|Drama|Musical"),
        ("Jurassic Park (1993)", "Action|Adventure|Sci-Fi|Thriller"),
        ("Schindler's List (1993)", "Drama|War"),
        ("Silence of the Lambs, The (1991)", "Crime|Horror|Thriller"),
        ("Terminator 2: Judgment Day (1991)", "Action|Sci-Fi"),
        ("Fargo (1996)", "Comedy|Crime|Drama|Thriller"),
        ("Trainspotting (1996)", "Comedy|Drama"),
        ("Star Wars: Episode IV - A New Hope (1977)", "Action|Adventure|Sci-Fi"),
        ("Star Wars: Episode V - The Empire Strikes Back (1980)", "Action|Adventure|Sci-Fi"),
        ("Star Wars: Episode VI - Return of the Jedi (1983)", "Action|Adventure|Sci-Fi"),
        ("GoodFellas (1990)", "Crime|Drama"),
        ("Alien (1979)", "Horror|Sci-Fi"),
        ("Godfather, The (1972)", "Crime|Drama"),
        ("Godfather: Part II, The (1974)", "Crime|Drama"),
        ("Good Will Hunting (1997)", "Drama|Romance"),
        ("Titanic (1997)", "Drama|Romance"),
        ("Saving Private Ryan (1998)", "Action|Drama|War"),
        ("Matrix, The (1999)", "Action|Sci-Fi|Thriller"),
        ("Sixth Sense, The (1999)", "Drama|Horror|Mystery"),
        ("Fight Club (1999)", "Action|Crime|Drama|Thriller"),
        ("Gladiator (2000)", "Action|Adventure|Drama"),
        ("Memento (2000)", "Mystery|Thriller"),
        ("Lord of the Rings: The Fellowship of the Ring, The (2001)", "Adventure|Fantasy"),
        ("Lord of the Rings: The Two Towers, The (2002)", "Adventure|Fantasy"),
        ("Lord of the Rings: The Return of the King, The (2003)", "Adventure|Fantasy"),
        ("Spirited Away (Sen to Chihiro no kamikakushi) (2001)", "Adventure|Animation|Fantasy"),
        ("City of God (Cidade de Deus) (2002)", "Action|Adventure|Crime|Drama|Thriller"),
        ("Eternal Sunshine of the Spotless Mind (2004)", "Drama|Romance|Sci-Fi"),
        ("Incredibles, The (2004)", "Action|Adventure|Animation|Children|Comedy"),
        ("Batman Begins (2005)", "Action|Adventure"),
        ("Dark Knight, The (2008)", "Action|Crime|Drama"),
        ("Wall-E (2008)", "Adventure|Animation|Children|Romance|Sci-Fi"),
        ("Avatar (2009)", "Action|Adventure|Sci-Fi"),
        ("Inglourious Basterds (2009)", "Action|Drama|War"),
        ("Inception (2010)", "Action|Crime|Drama|Mystery|Sci-Fi|Thriller"),
        ("Interstellar (2014)", "Sci-Fi"),
        ("Django Unchained (2012)", "Action|Drama|Western"),
        ("Whiplash (2014)", "Drama"),
        ("Grand Budapest Hotel, The (2014)", "Comedy|Drama"),
        ("Mad Max: Fury Road (2015)", "Action|Adventure|Sci-Fi"),
        ("Inside Out (2015)", "Adventure|Animation|Children|Comedy|Drama")
    ]
    
    # Expand templates to 300 movies
    random.seed(42)
    np.random.seed(42)
    
    movies_list = []
    for i, (title, genres) in enumerate(movie_templates):
        movies_list.append({"movieId": i + 1, "title": title, "genres": genres})
        
    adjectives = ["Super", "Ultimate", "Final", "Lost", "Golden", "Secret", "Silent", "Dark", "Crazy", "Royal"]
    nouns = ["Destiny", "Journey", "Warriors", "Legacy", "Chronicles", "Force", "Shadow", "Galaxy", "Empire", "Legend"]
    extra_genres = ["Action|Thriller", "Comedy|Drama", "Horror", "Documentary", "Drama|Romance", "Adventure|Sci-Fi"]
    
    # Generate additional movies to have 250 movies total
    current_id = len(movies_list) + 1
    while len(movies_list) < 250:
        adj = random.choice(adjectives)
        noun = random.choice(nouns)
        year = random.randint(1990, 2024)
        title = f"{adj} {noun} ({year})"
        genres = random.choice(extra_genres)
        movies_list.append({"movieId": current_id, "title": title, "genres": genres})
        current_id += 1
        
    movies_df = pd.DataFrame(movies_list)
    movies_df.to_csv(os.path.join(dest_dir, "movies.csv"), index=False)
    
    # 2. Generate Ratings based on latent tastes
    # Let's define 6 taste groups for 150 users
    num_users = 150
    user_groups = []
    # Assign each user to a primary taste group
    # 0: Action/Sci-Fi/Adventure
    # 1: Comedy/Romance
    # 2: Children/Animation
    # 3: Drama/War/Documentary
    # 4: Horror/Thriller/Mystery
    # 5: General/Mix
    for u in range(1, num_users + 1):
        group = u % 6
        user_groups.append((u, group))
        
    ratings_list = []
    
    for u, group in user_groups:
        # Number of ratings for this user
        num_ratings = random.randint(30, 80)
        
        # Determine movie preference scores based on genre matching
        scored_movies = []
        for _, row in movies_df.iterrows():
            m_id = row["movieId"]
            genres = row["genres"]
            
            # Base preference score
            pref = 2.0
            
            # Add preference based on group
            if group == 0 and any(g in genres for g in ["Action", "Sci-Fi", "Adventure"]):
                pref += 2.5
            elif group == 1 and any(g in genres for g in ["Comedy", "Romance"]):
                pref += 2.5
            elif group == 2 and any(g in genres for g in ["Children", "Animation", "Fantasy"]):
                pref += 2.5
            elif group == 3 and any(g in genres for g in ["Drama", "War", "Documentary"]):
                pref += 2.5
            elif group == 4 and any(g in genres for g in ["Horror", "Thriller", "Mystery"]):
                pref += 2.5
            elif group == 5:
                # Random preferences
                pref += random.uniform(0.5, 2.0)
                
            # Add small random noise to preference
            pref += random.uniform(-0.5, 0.5)
            scored_movies.append((m_id, pref))
            
        # Sort movies by preference and select top ones + some random ones
        scored_movies.sort(key=lambda x: x[1], reverse=True)
        
        # Take a mix of top preferred movies and random movies
        top_candidates = [m[0] for m in scored_movies[:50]]
        other_candidates = [m[0] for m in scored_movies[50:]]
        
        chosen_top = random.sample(top_candidates, min(len(top_candidates), int(num_ratings * 0.7)))
        chosen_other = random.sample(other_candidates, min(len(other_candidates), num_ratings - len(chosen_top)))
        
        chosen_movies = chosen_top + chosen_other
        
        for m_id in chosen_movies:
            # Determine rating based on preference score
            pref = next(m[1] for m in scored_movies if m[0] == m_id)
            # Clip rating between 0.5 and 5.0 and round to 0.5 increments
            rating = np.clip(round(pref * 2) / 2, 0.5, 5.0)
            
            timestamp = 1260759144 + random.randint(-10000000, 10000000)
            ratings_list.append({
                "userId": u,
                "movieId": m_id,
                "rating": rating,
                "timestamp": timestamp
            })
            
    ratings_df = pd.DataFrame(ratings_list)
    ratings_df.to_csv(os.path.join(dest_dir, "ratings.csv"), index=False)
    
    logger.info(f"Generated synthetic dataset: {len(movies_df)} movies and {len(ratings_df)} ratings.")
    return dest_dir

def download_movielens_dataset(dest_dir: str = "dataset") -> str:
    """
    Downloads and extracts the MovieLens ml-latest-small dataset.
    Falls back to generating a realistic synthetic dataset if offline.
    """
    os.makedirs(dest_dir, exist_ok=True)
    zip_path = os.path.join(dest_dir, "ml-latest-small.zip")
    extracted_folder = os.path.join(dest_dir, "ml-latest-small")
    
    # Check if files already exist
    if os.path.exists(extracted_folder) and os.path.exists(os.path.join(extracted_folder, "ratings.csv")):
        logger.info("MovieLens dataset already exists locally.")
        return extracted_folder
        
    url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
    logger.info(f"Downloading MovieLens dataset from {url}...")
    
    try:
        urllib.request.urlretrieve(url, zip_path)
        logger.info("Download completed. Extracting zip archive...")
        
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(dest_dir)
            
        logger.info(f"Dataset extracted successfully to {extracted_folder}")
        
        # Clean up zip file
        if os.path.exists(zip_path):
            os.remove(zip_path)
            
    except Exception as e:
        logger.warning(f"Failed to download dataset: {e}. Falling back to generating a realistic synthetic dataset.")
        # Fall back to synthetic generation
        generate_synthetic_dataset(extracted_folder)
        
    return extracted_folder

def inject_custom_css():
    """Injects premium Netflix/Amazon-style CSS into the Streamlit application."""
    css = """
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@400;600;800&display=swap" rel="stylesheet">
    <style>
        /* General Page Styling */
        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }
        h1, h2, h3, h4, h5, h6 {
            font-family: 'Outfit', sans-serif;
            color: #FFFFFF;
        }
        
        /* Premium Background & Sidebar */
        .stApp {
            background-color: #0A0E1A;
            background-image: radial-gradient(at 0% 0%, rgba(13, 27, 42, 0.8) 0, transparent 50%),
                              radial-gradient(at 50% 0%, rgba(27, 38, 59, 0.4) 0, transparent 50%),
                              radial-gradient(at 100% 0%, rgba(65, 90, 119, 0.3) 0, transparent 50%);
            color: #E0E1DD;
        }
        
        [data-testid="stSidebar"] {
            background-color: #0d121f !important;
            border-right: 1px solid #1f2a44;
        }
        
        /* Metric Cards */
        div[data-testid="stMetric"] {
            background: rgba(30, 41, 59, 0.4);
            border: 1px solid rgba(255, 255, 255, 0.05);
            border-radius: 12px;
            padding: 15px 20px;
            box-shadow: 0 4px 30px rgba(0, 0, 0, 0.2);
            backdrop-filter: blur(5px);
            transition: all 0.3s ease;
        }
        div[data-testid="stMetric"]:hover {
            border-color: #00b4d8;
            box-shadow: 0 4px 20px rgba(0, 180, 216, 0.25);
            transform: translateY(-2px);
        }
        
        /* Custom Movie Recommendation Cards */
        .movie-card {
            background: linear-gradient(145deg, #111a2e, #0a1120);
            border: 1px solid #1f2e4d;
            border-radius: 16px;
            padding: 20px;
            margin-bottom: 20px;
            box-shadow: 0 10px 20px rgba(0,0,0,0.3);
            transition: all 0.3s cubic-bezier(0.4, 0, 0.2, 1);
            position: relative;
            overflow: hidden;
        }
        .movie-card::before {
            content: '';
            position: absolute;
            top: 0; left: 0; right: 0; height: 4px;
            background: linear-gradient(90deg, #00b4d8, #90e0ef);
            opacity: 0;
            transition: opacity 0.3s ease;
        }
        .movie-card:hover {
            transform: scale(1.02);
            border-color: #00b4d8;
            box-shadow: 0 15px 30px rgba(0, 180, 216, 0.15);
        }
        .movie-card:hover::before {
            opacity: 1;
        }
        
        .movie-title {
            font-size: 1.25rem;
            font-weight: 700;
            margin-bottom: 8px;
            color: #ffffff;
            font-family: 'Outfit', sans-serif;
        }
        .movie-genres {
            font-size: 0.85rem;
            color: #90e0ef;
            margin-bottom: 12px;
            text-transform: uppercase;
            letter-spacing: 1px;
            font-weight: 600;
        }
        .movie-score {
            font-size: 1.1rem;
            font-weight: bold;
            color: #00b4d8;
            background: rgba(0, 180, 216, 0.1);
            padding: 4px 10px;
            border-radius: 8px;
            display: inline-block;
            margin-bottom: 10px;
        }
        .movie-reason {
            font-size: 0.9rem;
            color: #a5a9b8;
            border-top: 1px solid #1f2e4d;
            padding-top: 10px;
            margin-top: 10px;
            font-style: italic;
        }
        
        /* Badges */
        .badge {
            background-color: #1e293b;
            color: #e2e8f0;
            font-size: 0.75rem;
            font-weight: 600;
            padding: 4px 8px;
            border-radius: 9999px;
            margin-right: 6px;
            border: 1px solid #334155;
            display: inline-block;
        }
        .badge-score {
            background-color: rgba(16, 185, 129, 0.15);
            color: #10b981;
            border: 1px solid rgba(16, 185, 129, 0.3);
        }
        
        /* Carousel styling */
        .carousel-container {
            display: flex;
            overflow-x: auto;
            gap: 15px;
            padding: 10px 0;
            scrollbar-width: thin;
            scrollbar-color: #1f2e4d #0a1120;
        }
        .carousel-item {
            flex: 0 0 250px;
            min-width: 250px;
        }
        
        /* Custom buttons styling */
        .stButton>button {
            background: linear-gradient(90deg, #0077b6, #00b4d8) !important;
            color: white !important;
            font-family: 'Outfit', sans-serif !important;
            font-weight: 600 !important;
            border: none !important;
            border-radius: 8px !important;
            padding: 8px 24px !important;
            transition: all 0.3s ease !important;
        }
        .stButton>button:hover {
            transform: translateY(-2px) !important;
            box-shadow: 0 5px 15px rgba(0, 180, 216, 0.4) !important;
        }
        
        /* Center container for forms/results */
        .premium-container {
            background: rgba(15, 23, 42, 0.6);
            border: 1px solid #1e293b;
            border-radius: 12px;
            padding: 25px;
            margin-bottom: 25px;
        }
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)
