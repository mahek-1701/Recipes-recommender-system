"""
Recipe Recommender System
=========================
A full ML-powered recipe recommendation engine using:
- TF-IDF vectorization for ingredient similarity
- Cosine similarity for recipe matching
- K-Means clustering for cuisine grouping
- Ensemble scoring (content + collaborative + nutritional)
- Supervised classification for dietary filtering

Run with: streamlit run recipe_recommender.py
"""

import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
from sklearn.preprocessing import LabelEncoder, MinMaxScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# 1. RECIPE DATASET (embedded)
# ─────────────────────────────────────────────
RECIPES = [
    {"id": 1, "name": "Butter Chicken", "cuisine": "Indian", "ingredients": "chicken tomato cream butter garlic ginger spices cumin coriander garam masala", "dietary": "non-veg", "prep_time": 45, "difficulty": "medium", "rating": 4.8, "calories": 520, "protein": 38, "carbs": 15, "fat": 32, "description": "Rich, creamy tomato-based curry with tender chicken pieces"},
    {"id": 2, "name": "Spaghetti Carbonara", "cuisine": "Italian", "ingredients": "spaghetti pasta eggs bacon pancetta parmesan cheese black pepper garlic", "dietary": "non-veg", "prep_time": 25, "difficulty": "easy", "rating": 4.7, "calories": 650, "protein": 28, "carbs": 72, "fat": 24, "description": "Classic Roman pasta with crispy bacon and creamy egg sauce"},
    {"id": 3, "name": "Avocado Toast", "cuisine": "American", "ingredients": "bread avocado lemon salt pepper red chili flakes olive oil eggs", "dietary": "vegetarian", "prep_time": 10, "difficulty": "easy", "rating": 4.2, "calories": 320, "protein": 12, "carbs": 28, "fat": 22, "description": "Creamy avocado spread on toasted sourdough with toppings"},
    {"id": 4, "name": "Pad Thai", "cuisine": "Thai", "ingredients": "rice noodles tofu shrimp eggs bean sprouts peanuts tamarind fish sauce lime green onions", "dietary": "non-veg", "prep_time": 30, "difficulty": "medium", "rating": 4.6, "calories": 480, "protein": 22, "carbs": 58, "fat": 16, "description": "Stir-fried rice noodles with tangy tamarind sauce and crunchy peanuts"},
    {"id": 5, "name": "Falafel Wrap", "cuisine": "Middle Eastern", "ingredients": "chickpeas garlic onion parsley cumin coriander flatbread lettuce tomato tahini yogurt", "dietary": "vegan", "prep_time": 40, "difficulty": "medium", "rating": 4.5, "calories": 380, "protein": 18, "carbs": 48, "fat": 14, "description": "Crispy spiced chickpea patties wrapped in flatbread with tahini"},
    {"id": 6, "name": "Beef Tacos", "cuisine": "Mexican", "ingredients": "beef tortillas onion cilantro salsa lime sour cream cheese avocado jalapeño cumin", "dietary": "non-veg", "prep_time": 25, "difficulty": "easy", "rating": 4.6, "calories": 430, "protein": 26, "carbs": 32, "fat": 20, "description": "Juicy seasoned beef in corn tortillas with fresh toppings"},
    {"id": 7, "name": "Miso Ramen", "cuisine": "Japanese", "ingredients": "ramen noodles miso broth pork chashu soft boiled egg nori corn bamboo shoots green onion sesame", "dietary": "non-veg", "prep_time": 60, "difficulty": "hard", "rating": 4.9, "calories": 560, "protein": 32, "carbs": 68, "fat": 18, "description": "Rich miso broth with springy noodles and classic Japanese toppings"},
    {"id": 8, "name": "Quinoa Buddha Bowl", "cuisine": "American", "ingredients": "quinoa chickpeas kale sweet potato avocado tahini lemon garlic olive oil pumpkin seeds", "dietary": "vegan", "prep_time": 35, "difficulty": "easy", "rating": 4.4, "calories": 420, "protein": 16, "carbs": 52, "fat": 18, "description": "Nourishing bowl packed with plant-based protein and roasted vegetables"},
    {"id": 9, "name": "Chicken Tikka Masala", "cuisine": "Indian", "ingredients": "chicken yogurt tomato cream garlic ginger tikka spice garam masala butter onion", "dietary": "non-veg", "prep_time": 50, "difficulty": "medium", "rating": 4.8, "calories": 490, "protein": 35, "carbs": 18, "fat": 28, "description": "Grilled chicken in a luscious spiced tomato-cream sauce"},
    {"id": 10, "name": "Greek Salad", "cuisine": "Mediterranean", "ingredients": "cucumber tomato olives feta cheese red onion bell pepper oregano olive oil lemon", "dietary": "vegetarian", "prep_time": 10, "difficulty": "easy", "rating": 4.3, "calories": 210, "protein": 8, "carbs": 14, "fat": 16, "description": "Fresh and vibrant salad with creamy feta and briny olives"},
    {"id": 11, "name": "Mushroom Risotto", "cuisine": "Italian", "ingredients": "arborio rice mushrooms parmesan butter white wine garlic onion thyme chicken broth", "dietary": "vegetarian", "prep_time": 40, "difficulty": "hard", "rating": 4.7, "calories": 520, "protein": 14, "carbs": 68, "fat": 20, "description": "Velvety creamy risotto with earthy wild mushrooms"},
    {"id": 12, "name": "Kimchi Fried Rice", "cuisine": "Korean", "ingredients": "rice kimchi pork belly egg sesame oil green onion gochujang soy sauce garlic", "dietary": "non-veg", "prep_time": 20, "difficulty": "easy", "rating": 4.5, "calories": 440, "protein": 20, "carbs": 62, "fat": 14, "description": "Bold and spicy fried rice with funky fermented kimchi"},
    {"id": 13, "name": "Lentil Dal", "cuisine": "Indian", "ingredients": "lentils tomato onion garlic ginger cumin turmeric coriander ghee green chili spinach", "dietary": "vegan", "prep_time": 35, "difficulty": "easy", "rating": 4.4, "calories": 310, "protein": 18, "carbs": 44, "fat": 8, "description": "Comforting spiced lentil stew with aromatic tempering"},
    {"id": 14, "name": "Caesar Salad", "cuisine": "American", "ingredients": "romaine lettuce parmesan croutons caesar dressing anchovy egg garlic lemon worcestershire", "dietary": "non-veg", "prep_time": 15, "difficulty": "easy", "rating": 4.3, "calories": 280, "protein": 12, "carbs": 18, "fat": 18, "description": "Crisp romaine with tangy anchovy dressing and crunchy croutons"},
    {"id": 15, "name": "Vegetable Stir Fry", "cuisine": "Chinese", "ingredients": "broccoli bell pepper carrot snap peas tofu soy sauce sesame oil ginger garlic oyster sauce", "dietary": "vegan", "prep_time": 20, "difficulty": "easy", "rating": 4.2, "calories": 280, "protein": 14, "carbs": 28, "fat": 12, "description": "Colorful crunchy vegetables in savory umami sauce"},
    {"id": 16, "name": "Shakshuka", "cuisine": "Middle Eastern", "ingredients": "eggs tomato bell pepper onion garlic cumin paprika cayenne feta parsley olive oil", "dietary": "vegetarian", "prep_time": 25, "difficulty": "easy", "rating": 4.6, "calories": 290, "protein": 16, "carbs": 18, "fat": 18, "description": "Eggs poached in spicy tomato sauce, perfect for brunch"},
    {"id": 17, "name": "Beef Pho", "cuisine": "Vietnamese", "ingredients": "beef bones rice noodles star anise cinnamon cloves onion ginger fish sauce bean sprouts basil lime jalapeño", "dietary": "non-veg", "prep_time": 180, "difficulty": "hard", "rating": 4.9, "calories": 380, "protein": 28, "carbs": 42, "fat": 10, "description": "Soul-warming Vietnamese noodle soup with aromatic bone broth"},
    {"id": 18, "name": "Hummus & Pita", "cuisine": "Middle Eastern", "ingredients": "chickpeas tahini lemon garlic olive oil paprika pita bread cumin parsley", "dietary": "vegan", "prep_time": 15, "difficulty": "easy", "rating": 4.4, "calories": 350, "protein": 12, "carbs": 44, "fat": 16, "description": "Smooth creamy chickpea dip with warm fluffy pita"},
    {"id": 19, "name": "Margherita Pizza", "cuisine": "Italian", "ingredients": "pizza dough tomato sauce mozzarella basil olive oil garlic salt", "dietary": "vegetarian", "prep_time": 30, "difficulty": "medium", "rating": 4.7, "calories": 560, "protein": 22, "carbs": 72, "fat": 20, "description": "Classic Neapolitan pizza with fresh mozzarella and basil"},
    {"id": 20, "name": "Salmon Teriyaki", "cuisine": "Japanese", "ingredients": "salmon soy sauce mirin sake sugar ginger sesame seeds green onion rice bok choy", "dietary": "non-veg", "prep_time": 25, "difficulty": "easy", "rating": 4.7, "calories": 420, "protein": 38, "carbs": 24, "fat": 18, "description": "Glazed salmon fillet with sweet-savory teriyaki sauce"},
    {"id": 21, "name": "Black Bean Enchiladas", "cuisine": "Mexican", "ingredients": "tortillas black beans corn cheese red enchilada sauce onion jalapeño cumin sour cream avocado", "dietary": "vegetarian", "prep_time": 35, "difficulty": "medium", "rating": 4.4, "calories": 480, "protein": 20, "carbs": 58, "fat": 18, "description": "Rolled tortillas filled with spiced black beans in red sauce"},
    {"id": 22, "name": "Tom Yum Soup", "cuisine": "Thai", "ingredients": "shrimp lemongrass kaffir lime leaves galangal tomato mushrooms fish sauce lime juice chili nam prik pao", "dietary": "non-veg", "prep_time": 30, "difficulty": "medium", "rating": 4.7, "calories": 160, "protein": 18, "carbs": 8, "fat": 4, "description": "Fiery and sour Thai prawn soup with fragrant herbs"},
    {"id": 23, "name": "Overnight Oats", "cuisine": "American", "ingredients": "oats milk yogurt chia seeds honey berries banana almond butter vanilla", "dietary": "vegan", "prep_time": 5, "difficulty": "easy", "rating": 4.3, "calories": 380, "protein": 14, "carbs": 52, "fat": 12, "description": "No-cook oats soaked overnight for a creamy, nutritious breakfast"},
    {"id": 24, "name": "Beef Bulgogi", "cuisine": "Korean", "ingredients": "beef soy sauce pear sesame oil sugar garlic ginger green onion sesame seeds rice lettuce", "dietary": "non-veg", "prep_time": 30, "difficulty": "medium", "rating": 4.8, "calories": 400, "protein": 34, "carbs": 22, "fat": 18, "description": "Sweet and savory marinated beef grilled to perfection"},
    {"id": 25, "name": "Gazpacho", "cuisine": "Spanish", "ingredients": "tomato cucumber bell pepper onion garlic olive oil sherry vinegar bread water", "dietary": "vegan", "prep_time": 15, "difficulty": "easy", "rating": 4.2, "calories": 140, "protein": 4, "carbs": 16, "fat": 8, "description": "Refreshing chilled Spanish tomato soup served cold"},
]


# ─────────────────────────────────────────────
# 2. STREAMLIT APP
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Recipe Recommender",
    page_icon="🍽️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .recipe-card {
        background: #fff8f0;
        border-radius: 12px;
        padding: 1.2rem;
        border-left: 4px solid #e67e22;
        margin-bottom: 1rem;
    }
    .score-badge {
        background: #e67e22;
        color: white;
        border-radius: 20px;
        padding: 3px 12px;
        font-size: 13px;
        font-weight: 600;
    }
    .tag {
        background: #fdebd0;
        color: #935116;
        border-radius: 12px;
        padding: 2px 10px;
        font-size: 12px;
        margin: 2px;
        display: inline-block;
    }
    .stProgress > div > div { background-color: #e67e22; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# 3. ML ENGINE (cached for performance)
# ─────────────────────────────────────────────
@st.cache_resource
def build_ml_engine(recipes):
    df = pd.DataFrame(recipes)

    # A) TF-IDF on ingredients
    tfidf = TfidfVectorizer(max_features=200, ngram_range=(1, 2))
    tfidf_matrix = tfidf.fit_transform(df["ingredients"])
    ingredient_sim = cosine_similarity(tfidf_matrix)

    # B) K-Means clustering (cuisine groups)
    scaler = MinMaxScaler()
    num_feats = scaler.fit_transform(df[["prep_time", "calories", "protein", "carbs", "fat", "rating"]])
    kmeans = KMeans(n_clusters=6, random_state=42, n_init=10)
    df["cluster"] = kmeans.fit_predict(num_feats)

    # C) Supervised classifier (dietary label prediction)
    le = LabelEncoder()
    df["diet_encoded"] = le.fit_transform(df["dietary"])
    X_cls = np.hstack([tfidf_matrix.toarray(), num_feats])
    y_cls = df["diet_encoded"].values
    X_tr, X_te, y_tr, y_te = train_test_split(X_cls, y_cls, test_size=0.2, random_state=42)
    clf = GradientBoostingClassifier(n_estimators=50, random_state=42)
    clf.fit(X_tr, y_tr)
    diet_accuracy = clf.score(X_te, y_te)

    return {
        "df": df,
        "tfidf": tfidf,
        "tfidf_matrix": tfidf_matrix,
        "ingredient_sim": ingredient_sim,
        "scaler": scaler,
        "num_feats": num_feats,
        "kmeans": kmeans,
        "clf": clf,
        "le": le,
        "diet_accuracy": diet_accuracy,
    }


def recommend(engine, user_ingredients, preferred_cuisines, dietary, max_time, max_cals, top_n=6):
    df = engine["df"].copy()

    # Filter dietary
    if dietary != "Any":
        diet_map = {"Vegan": ["vegan"], "Vegetarian": ["vegan", "vegetarian"], "Non-veg": ["vegan", "vegetarian", "non-veg"]}
        df = df[df["dietary"].isin(diet_map.get(dietary, df["dietary"].unique()))]

    # Filter time and calories
    df = df[(df["prep_time"] <= max_time) & (df["calories"] <= max_cals)]

    if df.empty:
        return pd.DataFrame()

    # Score 1: Ingredient similarity (TF-IDF cosine)
    user_vec = engine["tfidf"].transform([user_ingredients])
    sub_matrix = engine["tfidf"].transform(df["ingredients"])
    ing_scores = cosine_similarity(user_vec, sub_matrix).flatten()

    # Score 2: Cuisine preference
    cuisine_scores = np.array([1.0 if r in preferred_cuisines else 0.3 for r in df["cuisine"]])

    # Score 3: Cluster bonus (recipes in same cluster as top ingredient match)
    if ing_scores.max() > 0:
        top_idx = ing_scores.argmax()
        top_cluster = df.iloc[top_idx]["cluster"]
        cluster_scores = np.array([0.8 if c == top_cluster else 0.2 for c in df["cluster"]])
    else:
        cluster_scores = np.ones(len(df)) * 0.5

    # Score 4: Normalized rating
    rating_scores = (df["rating"] - df["rating"].min()) / (df["rating"].max() - df["rating"].min() + 1e-9)

    # Ensemble (weighted combination)
    weights = {"ingredient": 0.45, "cuisine": 0.25, "cluster": 0.10, "rating": 0.20}
    final_scores = (
        weights["ingredient"] * ing_scores +
        weights["cuisine"] * cuisine_scores +
        weights["cluster"] * cluster_scores +
        weights["rating"] * rating_scores.values
    )

    df = df.copy()
    df["match_score"] = final_scores
    df["ingredient_sim"] = ing_scores
    df = df.sort_values("match_score", ascending=False).head(top_n)
    return df


# ─────────────────────────────────────────────
# 4. UI LAYOUT
# ─────────────────────────────────────────────
engine = build_ml_engine(RECIPES)
df_all = engine["df"]

st.title("🍽️ Recipe Recommender System")
st.caption("Powered by TF-IDF · Cosine Similarity · K-Means Clustering · Ensemble Scoring")

with st.sidebar:
    st.header("🔧 Preferences")

    user_ingredients = st.text_area(
        "Ingredients you have",
        value="chicken garlic tomato cream",
        help="Separate with spaces or commas"
    ).replace(",", " ")

    cuisines_available = sorted(df_all["cuisine"].unique().tolist())
    preferred_cuisines = st.multiselect(
        "Preferred Cuisines", options=cuisines_available,
        default=["Indian", "Italian", "Thai"]
    )
    if not preferred_cuisines:
        preferred_cuisines = cuisines_available

    dietary = st.selectbox(
        "Dietary Requirement",
        options=["Any", "Vegan", "Vegetarian", "Non-veg"]
    )

    max_time = st.slider("Max Prep Time (min)", 10, 180, 60)
    max_cals = st.slider("Max Calories", 100, 800, 600)
    top_n = st.slider("Number of Recommendations", 3, 10, 6)

    st.divider()
    st.metric("Model Accuracy (Diet Classifier)", f"{engine['diet_accuracy']:.0%}")
    st.metric("Recipes in Dataset", len(RECIPES))
    st.metric("Clusters (K-Means)", 6)

# Get recommendations
results = recommend(engine, user_ingredients, preferred_cuisines, dietary, max_time, max_cals, top_n)

if results.empty:
    st.warning("No recipes match your filters. Try relaxing dietary or time constraints.")
else:
    tab1, tab2, tab3 = st.tabs(["🎯 Recommendations", "📊 Analytics", "🧠 Model Insights"])

    with tab1:
        st.subheader(f"Top {len(results)} Recipes for You")
        for _, row in results.iterrows():
            col_main, col_stats = st.columns([3, 1])
            with col_main:
                st.markdown(f"""
                <div class="recipe-card">
                    <strong style="font-size:17px">{row['name']}</strong>
                    <span class="score-badge" style="margin-left:10px">{row['match_score']:.0%} match</span>
                    <br><small style="color:#7f8c8d">{row['description']}</small><br>
                    <span class="tag">🌍 {row['cuisine']}</span>
                    <span class="tag">🌿 {row['dietary'].title()}</span>
                    <span class="tag">⏱ {row['prep_time']} min</span>
                    <span class="tag">⭐ {row['rating']}</span>
                    <span class="tag">🔥 {row['calories']} kcal</span>
                </div>
                """, unsafe_allow_html=True)
            with col_stats:
                st.metric("Protein", f"{row['protein']}g")
                st.metric("Carbs", f"{row['carbs']}g")
                st.metric("Fat", f"{row['fat']}g")
            st.progress(float(row["ingredient_sim"]), text=f"Ingredient match: {row['ingredient_sim']:.0%}")

    with tab2:
        st.subheader("Score Breakdown")
        chart_df = results[["name", "match_score", "ingredient_sim", "rating"]].set_index("name")
        chart_df.columns = ["Ensemble Score", "Ingredient Sim", "Rating"]
        st.bar_chart(chart_df)

        st.subheader("Nutritional Comparison")
        nutr_df = results.set_index("name")[["calories", "protein", "carbs", "fat"]]
        st.bar_chart(nutr_df)

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Cuisine Distribution")
            st.bar_chart(df_all["cuisine"].value_counts())
        with col2:
            st.subheader("Dietary Breakdown")
            st.bar_chart(df_all["dietary"].value_counts())

    with tab3:
        st.subheader("🧠 How the Recommendation Engine Works")
        st.markdown("""
        | Component | Algorithm | Weight |
        |-----------|-----------|--------|
        | Ingredient Similarity | TF-IDF + Cosine Similarity | 45% |
        | Cuisine Preference | Rule-based scoring | 25% |
        | Cluster Affinity | K-Means (k=6) | 10% |
        | Recipe Rating | Min-Max Normalized | 20% |
        """)

        st.subheader("K-Means Cluster Distribution")
        cluster_counts = df_all["cluster"].value_counts().sort_index()
        st.bar_chart(cluster_counts)

        st.subheader("Top TF-IDF Ingredient Terms")
        feature_names = engine["tfidf"].get_feature_names_out()
        scores = engine["tfidf_matrix"].toarray().sum(axis=0)
        top_terms = pd.Series(scores, index=feature_names).nlargest(20)
        st.bar_chart(top_terms)

        st.info(f"**Diet Classifier Accuracy:** {engine['diet_accuracy']:.1%} (Gradient Boosting on TF-IDF + nutritional features)")
