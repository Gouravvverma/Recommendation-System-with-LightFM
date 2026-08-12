import os
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.decomposition import PCA
import joblib

# Import custom modules
from utils import inject_custom_css, download_movielens_dataset
from preprocessing import RecommendationDataPipeline
from recommendation import RecommendationEngine
from explainability import ExplainabilityEngine
from reports import generate_pdf_report, export_history_to_csv
from train_model import train_and_save_all

# Set Streamlit Page Config
st.set_page_config(
    page_title="Hybrid RecSys Dashboard - LightFM",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Inject Custom CSS styles
inject_custom_css()

# Verify Models Folder and files exist; if not, trigger baseline training
if not os.path.exists("models/data_pipeline.pkl") or not os.path.exists("models/hybrid_model.pkl"):
    st.info("Baseline recommendation models not found. Running initial training pipeline (this runs once)...")
    with st.spinner("Training baseline models..."):
        train_and_save_all(epochs=10, no_components=10, learning_rate=0.05)
    st.success("Baseline models trained successfully!")

# Initialize Engines
@st.cache_resource
def load_engines():
    recsys = RecommendationEngine("models")
    explainer = ExplainabilityEngine("models")
    return recsys, explainer

recsys_engine, explainer_engine = load_engines()

# Sidebar Navigation
st.sidebar.markdown("<h2 style='text-align: center; color: #00b4d8; font-family: Outfit;'>RECSYS PRO</h2>", unsafe_allow_html=True)
st.sidebar.markdown("<p style='text-align: center; font-size: 0.85rem; color: #8892b0; margin-top: -15px;'>Hybrid Recommendation System</p>", unsafe_allow_html=True)
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation Menu",
    [
        "Home", 
        "Dataset Analysis", 
        "Visualizations", 
        "Model Training", 
        "Recommendation Engine", 
        "Explainability", 
        "Reports", 
        "About"
    ]
)

# Helper function to reload cached engines after retraining
def reset_engines_cache():
    st.cache_resource.clear()

# --- Page 1: Home ---
if page == "Home":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800; font-size: 2.8rem; background: linear-gradient(90deg, #FFFFFF, #90e0ef); -webkit-background-clip: text; -webkit-text-fill-color: transparent;'>Hybrid Recommendation Platform</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size: 1.15rem; color: #8892b0;'>An intelligent Movie Recommendation Engine powered by Collaborative Filtering, Content-Based Filtering, and Hybrid Matrix Factorization (LightFM).</p>", unsafe_allow_html=True)
    st.spacer = st.empty()
    
    # KPIs
    st.subheader("System Performance & Statistics")
    
    col1, col2, col3, col4 = st.columns(4)
    
    num_users = recsys_engine.pipeline.num_users
    num_items = recsys_engine.pipeline.num_items
    num_ratings = len(recsys_engine.ratings_df)
    avg_rating = recsys_engine.ratings_df["rating"].mean()
    
    # Load metrics comparison
    metrics = joblib.load("models/metrics_comparison.pkl")
    best_model_auc = metrics["Collaborative (SVD)"]["AUC"] * 100
    hybrid_auc = metrics["Hybrid (LightFM)"]["AUC"] * 100
    
    col1.metric("Total Users", f"{num_users:,}", help="Active users in the database")
    col2.metric("Total Movies", f"{num_items:,}", help="Total catalog size")
    col3.metric("Total Ratings", f"{num_ratings:,}", help="Historical interactions")
    col4.metric("Avg Catalog Rating", f"{avg_rating:.2f} ⭐", help="Average score of catalog ratings")
    
    st.divider()
    
    # Display accuracy cards
    st.subheader("Model Validation Accuracy (AUC)")
    m_col1, m_col2, m_col3, m_col4 = st.columns(4)
    m_col1.metric("Collaborative (SVD)", f"{best_model_auc:.1f}%", delta="Highest Score")
    m_col2.metric("Hybrid (LightFM)", f"{hybrid_auc:.1f}%", delta="Content Aware")
    m_col3.metric("Content-Based", f"{metrics['Content-Based']['AUC']*100:.1f}%")
    m_col4.metric("Popularity Baseline", f"{metrics['Popularity']['AUC']*100:.1f}%")
    
    st.divider()
    
    # Trending Carousel
    st.subheader("Trending Now - Popular Favorites")
    popular_movies = recsys_engine.get_recommendations(user_id=1, model_name="Popularity", top_n=8)
    
    # Render custom cards in columns
    cols = st.columns(4)
    for idx, row in popular_movies.iterrows():
        col_idx = idx % 4
        # Format genres
        genres_badges = "".join([f"<span class='badge'>{g}</span>" for g in row['genres'].split('|')[:3]])
        
        cols[col_idx].markdown(
            f"""
            <div class="movie-card">
                <div class="movie-title">{row['title']}</div>
                <div class="movie-genres">{genres_badges}</div>
                <div class="movie-score">⭐ {row['score']:.1f} Rating</div>
                <div class="movie-reason">Trending Choice</div>
            </div>
            """, 
            unsafe_allow_html=True
        )

# --- Page 2: Dataset Analysis ---
elif page == "Dataset Analysis":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Exploratory Data Analysis</h1>", unsafe_allow_html=True)
    st.write("Understand ratings behaviors, movie categories, and user actions.")
    
    df_ratings = recsys_engine.ratings_df
    df_movies = recsys_engine.movies_df
    
    tab1, tab2, tab3 = st.tabs(["Ratings Distribution", "User Activity", "Movie Popularity"])
    
    with tab1:
        st.subheader("How Users Rate Movies")
        # Plotly rating count
        ratings_counts = df_ratings["rating"].value_counts().sort_index().reset_index()
        ratings_counts.columns = ["Rating", "Count"]
        
        fig = px.bar(
            ratings_counts, x="Rating", y="Count", 
            labels={"Rating": "Star Rating", "Count": "Number of Ratings"},
            color="Count", color_continuous_scale="Viridis",
            template="plotly_dark"
        )
        fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig, use_container_width=True)
        
    with tab2:
        st.subheader("Top 10 Most Active Users")
        user_counts = df_ratings["userId"].value_counts().head(10).reset_index()
        user_counts.columns = ["User ID", "Ratings Count"]
        user_counts["User ID"] = user_counts["User ID"].astype(str)
        
        fig2 = px.bar(
            user_counts, x="User ID", y="Ratings Count",
            color="Ratings Count", color_continuous_scale="Blues",
            template="plotly_dark"
        )
        fig2.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)
        
    with tab3:
        st.subheader("Top 10 Most Rated Movies")
        movie_counts = df_ratings.merge(df_movies, on="movie_idx")["title"].value_counts().head(10).reset_index()
        movie_counts.columns = ["Movie Title", "Ratings Count"]
        
        fig3 = px.bar(
            movie_counts, x="Ratings Count", y="Movie Title", orientation='h',
            color="Ratings Count", color_continuous_scale="Purples",
            template="plotly_dark"
        )
        fig3.update_layout(yaxis={'categoryorder':'total ascending'}, plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig3, use_container_width=True)

# --- Page 3: Visualizations ---
elif page == "Visualizations":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Latent Space & Embeddings</h1>", unsafe_allow_html=True)
    st.write("Visualize the high-dimensional movie embeddings projected into 2D space using Principal Component Analysis (PCA).")
    
    # Extract item representations from Hybrid model
    _, embeddings = recsys_engine.hybrid_model.get_item_representations(recsys_engine.hybrid_item_features)
    
    # Filter to top 200 most popular movies to make visualization readable
    top_movie_indices = recsys_engine.ratings_df["movie_idx"].value_counts().head(200).index.values
    top_embeddings = embeddings[top_movie_indices]
    
    # Run PCA to 2D
    pca = PCA(n_components=2, random_state=42)
    embeddings_2d = pca.fit_transform(top_embeddings)
    
    # Prepare DataFrame
    plot_rows = []
    for idx, (x, y) in zip(top_movie_indices, embeddings_2d):
        movie_row = recsys_engine.movies_df[recsys_engine.movies_df["movie_idx"] == idx].iloc[0]
        plot_rows.append({
            "Title": movie_row["title"],
            "Primary Genre": movie_row["genres"].split("|")[0],
            "All Genres": movie_row["genres"].replace("|", ", "),
            "PC1": x,
            "PC2": y
        })
        
    plot_df = pd.DataFrame(plot_rows)
    
    st.subheader("PCA Projection of Movie Latent Semantics")
    fig = px.scatter(
        plot_df, x="PC1", y="PC2", color="Primary Genre",
        hover_data=["Title", "All Genres"],
        title="2D Semantic Mapping of Popular Movies (Clustered by Latent Features)",
        template="plotly_dark",
        height=650
    )
    fig.update_traces(marker=dict(size=8, opacity=0.8, line=dict(width=0.5, color='white')))
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("💡 **Interpretation:** Movies closer to each other share similar latent properties learned by the Hybrid matrix factorization model. Hover over the nodes to see movie titles and observe how action, animation, and romance movies naturally form semantic clusters.")

# --- Page 4: Model Training ---
elif page == "Model Training":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Model Training & Tuning</h1>", unsafe_allow_html=True)
    st.write("Tune recommendation hyperparameters, retrain the models, and inspect metrics.")
    
    metrics = joblib.load("models/metrics_comparison.pkl")
    
    # Display comparison table
    st.subheader("Performance Metrics Comparison (Precision@10, Recall@10, AUC)")
    metrics_rows = []
    for model_name, score_dict in metrics.items():
        metrics_rows.append({
            "Model Name": model_name,
            "Precision@10": f"{score_dict['Precision@10']:.4f}",
            "Recall@10": f"{score_dict['Recall@10']:.4f}",
            "AUC Score": f"{score_dict['AUC']:.4f}"
        })
    st.table(pd.DataFrame(metrics_rows))
    
    # Visual comparison Chart
    st.subheader("Comparison Chart")
    chart_data = []
    for model_name, score_dict in metrics.items():
        chart_data.append({"Model": model_name, "Metric": "AUC Score", "Value": score_dict["AUC"]})
        chart_data.append({"Model": model_name, "Metric": "Precision@10", "Value": score_dict["Precision@10"]})
        
    chart_df = pd.DataFrame(chart_data)
    fig = px.bar(
        chart_df, x="Model", y="Value", color="Metric", barmode="group",
        color_discrete_sequence=["#00b4d8", "#90e0ef"],
        template="plotly_dark"
    )
    fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
    st.plotly_chart(fig, use_container_width=True)
    
    st.divider()
    
    # Hyperparameter Inputs
    st.subheader("Fine-Tune Recommender Settings")
    col1, col2, col3 = st.columns(3)
    
    n_components = col1.slider("Embedding Dimensions (no_components)", 5, 40, 10, step=5)
    learning_rate = col2.slider("Learning Rate", 0.01, 0.20, 0.05, step=0.01)
    epochs = col3.slider("Training Epochs", 5, 30, 15, step=5)
    
    if st.button("Trigger Pipeline Training"):
        with st.status("Training all models in the pipeline...", expanded=True) as status:
            st.write("1. Reading raw MovieLens files...")
            st.write("2. Cleaning interactions and encoding Label IDs...")
            st.write("3. Generating multi-hot item features CSR matrices...")
            
            # Retrain
            train_and_save_all(epochs=epochs, no_components=n_components, learning_rate=learning_rate)
            
            st.write("4. Fitting Popularity, Collaborative SVD, Content-Based, and Hybrid Recommenders...")
            st.write("5. Saving model weights and updating validation matrices...")
            
            # Refresh engines cache
            reset_engines_cache()
            
            status.update(label="Training complete! Models updated.", state="complete")
        st.success("Recommenders successfully trained with new parameters! Refreshing dashboard data...")
        st.rerun()

# --- Page 5: Recommendation Engine ---
elif page == "Recommendation Engine":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Recommendation Engine</h1>", unsafe_allow_html=True)
    st.write("Select a User ID to receive top-N personalized movie recommendations.")
    
    # Select User ID
    user_ids = sorted(recsys_engine.ratings_df["userId"].unique())
    col1, col2, col3 = st.columns([1, 2, 1])
    
    u_id = col1.selectbox("Select User ID", user_ids, index=0)
    model_choice = col2.selectbox("Select Recommendation Model", ["Hybrid (LightFM)", "Collaborative (SVD)", "Content-Based", "Popularity"])
    top_n = col3.slider("Top N recommendations", 5, 20, 10, step=5)
    
    if st.button("Retrieve Recommendations"):
        st.session_state["recs_user_id"] = u_id
        st.session_state["recs_model_choice"] = model_choice
        st.session_state["recs_top_n"] = top_n
        
        # Get recommendations
        with st.spinner("Generating recommendations..."):
            recs_df = recsys_engine.get_recommendations(u_id, model_choice, top_n)
            
            # Calculate confidence score for SVD/Hybrid/Content
            u_idx = recsys_engine.pipeline.user_to_idx[u_id]
            
            if model_choice != "Popularity":
                # Compute raw score array for all movies to calculate confidence mapping
                num_items = recsys_engine.pipeline.num_items
                all_items = np.arange(num_items)
                
                if model_choice == "Collaborative (SVD)":
                    raw_scores = recsys_engine.svd_model.predict(np.full(num_items, u_idx), all_items)
                elif model_choice == "Content-Based":
                    raw_scores = recsys_engine.content_model.predict(np.full(num_items, u_idx), all_items)
                elif model_choice == "Hybrid (LightFM)":
                    raw_scores = recsys_engine.hybrid_model.predict(
                        np.full(num_items, u_idx), all_items,
                        user_features=None, item_features=recsys_engine.hybrid_item_features
                    )
                
                confidences = explainer_engine.calculate_confidence(raw_scores)
                # Map confidence to recommendation dataframe
                movie_confidences = [confidences[idx] for idx in recs_df["movie_idx"]]
                recs_df["score"] = movie_confidences
            else:
                # Popularity scoring mapping
                recs_df["score"] = recs_df["score"].apply(lambda x: round(x * 20, 1)) # standard scale
                
            st.session_state["recs_results"] = recs_df
            
    if "recs_results" in st.session_state and st.session_state["recs_user_id"] == u_id:
        recs_df = st.session_state["recs_results"]
        model_name = st.session_state["recs_model_choice"]
        
        st.subheader(f"Top Recommended Movies (Model: {model_name})")
        
        # Render cards
        cols = st.columns(3)
        for idx, row in recs_df.iterrows():
            col_idx = idx % 3
            # Format genres
            genres_badges = "".join([f"<span class='badge'>{g}</span>" for g in row['genres'].split('|')[:3]])
            
            score_txt = f"{row['score']}% Match" if model_name != "Popularity" else f"{row['score']/20:.2f} ⭐"
            
            cols[col_idx].markdown(
                f"""
                <div class="movie-card">
                    <div class="movie-title">{row['title']}</div>
                    <div class="movie-genres">{genres_badges}</div>
                    <div class="movie-score">{score_txt}</div>
                    <div class="movie-reason">{row['reason']}</div>
                </div>
                """, 
                unsafe_allow_html=True
            )
            
        st.divider()
        
        # Action Buttons for Reports
        st.subheader("Export Results")
        rep_col1, rep_col2 = st.columns(2)
        
        # CSV Log Trigger
        if rep_col1.button("Log to CSV History"):
            hist_path = export_history_to_csv(u_id, model_name, recs_df)
            st.success(f"Successfully logged recommendations to historical log file at models/recommendation_history.csv")
            
        # PDF Generation
        pdf_path = f"models/reports/report_user_{u_id}.pdf"
        generate_pdf_report(u_id, model_name, recs_df, pdf_path)
        
        with open(pdf_path, "rb") as f:
            pdf_bytes = f.read()
            
        rep_col2.download_button(
            label="Download PDF Report",
            data=pdf_bytes,
            file_name=f"Recommendation_Report_User_{u_id}.pdf",
            mime="application/pdf"
        )

# --- Page 6: Explainability ---
elif page == "Explainability":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Explainability & Trust</h1>", unsafe_allow_html=True)
    st.write("Understand recommendations, explore user profiles, and inspect feature alignments.")
    
    # Require recommendations selection first
    user_ids = sorted(recsys_engine.ratings_df["userId"].unique())
    u_id = st.selectbox("Choose User ID for Profile Explanation", user_ids, index=0)
    
    u_idx = recsys_engine.pipeline.user_to_idx[u_id]
    
    tab1, tab2, tab3 = st.tabs(["Genre Contribution", "Similar Users Profile", "Movie Neighborhoods"])
    
    with tab1:
        st.subheader("User Genre Interest Contribution")
        genre_contrib = explainer_engine.get_genre_contributions(u_idx)
        
        if len(genre_contrib) > 0:
            fig = px.pie(
                genre_contrib, values="Weight", names="Genre",
                title="Historical Interest Weights of User across Categories",
                color_discrete_sequence=px.colors.sequential.RdBu,
                template="plotly_dark"
            )
            fig.update_layout(plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
            st.plotly_chart(fig, use_container_width=True)
            
            st.write("Detailed breakdown:")
            st.dataframe(genre_contrib)
        else:
            st.warning("No interactions history found for this user.")
            
    with tab2:
        st.subheader("Nearest Collaborative Peers")
        st.write("Users with highly overlapping latent representation vectors (Collaborative filtering model).")
        
        model_choice = st.selectbox("Embedding Model Source", ["Hybrid (LightFM)", "Collaborative (SVD)"])
        similar_users = explainer_engine.get_similar_users(u_idx, model_choice, top_n=5)
        
        st.dataframe(similar_users)
        
    with tab3:
        st.subheader("Similar Movies (Movie Latent Space)")
        st.write("Find movies similar to a specific catalog item.")
        
        movie_titles = sorted(recsys_engine.movies_df["title"].unique())
        selected_movie = st.selectbox("Select Movie title", movie_titles)
        
        target_idx = recsys_engine.movies_df[recsys_engine.movies_df["title"] == selected_movie]["movie_idx"].values[0]
        
        sim_model_choice = st.selectbox("Similarity Basis Model", ["Hybrid (LightFM)", "Collaborative (SVD)", "Content-Based"])
        similar_movies = recsys_engine.get_similar_items(target_idx, sim_model_choice, top_n=5)
        
        st.dataframe(similar_movies)

# --- Page 7: Reports ---
elif page == "Reports":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>Reports & History Logs</h1>", unsafe_allow_html=True)
    st.write("Download historical recommendation csv runs or export custom pdf summaries.")
    
    history_file = "models/recommendation_history.csv"
    
    if os.path.exists(history_file):
        st.subheader("Recommendation Query History Logs")
        hist_df = pd.read_csv(history_file)
        
        st.dataframe(hist_df.tail(30))
        
        # Download buttons
        with open(history_file, "r") as f:
            csv_data = f.read()
            
        st.download_button(
            label="Download Complete CSV Log",
            data=csv_data,
            file_name="recommendation_history.csv",
            mime="text/csv"
        )
    else:
        st.info("No recommendation runs have been saved to the historical log file yet. Go to the 'Recommendation Engine' tab and click 'Log to CSV History' to create historical entries.")

# --- Page 8: About ---
elif page == "About":
    st.markdown("<h1 style='font-family: Outfit; font-weight: 800;'>About the Project</h1>", unsafe_allow_html=True)
    
    st.markdown(
        """
        ### Hybrid Recommendation System using LightFM
        
        This application represents a state-of-the-art hybrid recommendation system. It tackles the traditional limitations of isolated systems (Collaborative Filtering and Content-Based Filtering) using a hybrid approach.
        
        #### Core Methodology:
        1. **Popularity Recommender**: Used as a baseline and cold-start fallback. Computes IMDB weighted ratings based on interaction counts and scores.
        2. **Collaborative Filtering (SVD)**: Decomposes the user-item interaction matrix using Singular Value Decomposition, projecting users and items into a 10-dimensional latent space.
        3. **Content-Based Filtering**: Analyzes movie genres, building multi-hot TF-IDF profiles representing user interest, and scores movies using cosine similarities.
        4. **Hybrid model (LightFM API Fallback)**: Formulates representation vectors of users and items as linear combinations of their content features. User embeddings are optimized using pairwise Bayesian Personalized Ranking (BPR) loss, optimizing ranks rather than absolute values.
        """
    )
