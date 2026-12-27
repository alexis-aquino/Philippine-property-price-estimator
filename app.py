"""
Philippine Property Price Predictor - Streamlit Dashboard
Interactive tool for predicting metro Manila condo prices
"""

import streamlit as st
import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from property_features import add_listing_columns, build_features
from train_model import DATA_FILE, MODEL_FILE, train

# ============================================================================
# PAGE CONFIG
# ============================================================================
st.set_page_config(
    page_title="🏢 PH Property Price Estimator",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================================
# LOAD MODEL & DATA
# ============================================================================
@st.cache_resource(show_spinner="Training the model for the first time...")
def load_bundle():
    # model.pkl is not on GitHub, so build it on the first run.
    if not Path(MODEL_FILE).exists():
        return train()
    with open(MODEL_FILE, 'rb') as f:
        return pickle.load(f)

@st.cache_data
def load_data():
    return add_listing_columns(pd.read_csv(DATA_FILE))

bundle = load_bundle()
model = bundle['model']
test = bundle['test']
df = load_data()

# ============================================================================
# SIDEBAR - NAVIGATION
# ============================================================================
st.sidebar.title("🏠 PH Property Estimator")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "Select a page:",
    ["🎯 Price Predictor", "📊 Data Explorer", "📈 Model Insights", "ℹ️ About"]
)

# ============================================================================
# PAGE 1: PRICE PREDICTOR
# ============================================================================
if page == "🎯 Price Predictor":
    st.title("🎯 Property Price Predictor")
    st.markdown("Predict condo prices in Metro Manila based on property features")

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Property Details")

        bedrooms = st.slider("Bedrooms", min_value=1, max_value=5, value=2, step=1)
        bathrooms = st.slider("Bathrooms", min_value=1, max_value=6, value=1, step=1)
        floor_area = st.number_input("Floor Area (sqm)", min_value=17, max_value=435, value=50, step=5)
        city = st.selectbox("City", sorted(df['city'].unique()))

        st.markdown("**Amenities**")
        has_pool = st.checkbox("Swimming Pool", value=False)
        has_gym = st.checkbox("Gym/Fitness", value=False)
        has_parking = st.checkbox("Parking", value=False)
        has_balcony = st.checkbox("Balcony/Terrace", value=False)

    with col2:
        st.subheader("Location Details")

        # Get city-specific stats
        city_data = df[df['city'] == city]
        neighborhood = st.selectbox(
            "Neighborhood", city_data['neighborhood'].value_counts().index,
            help="Most common neighborhoods first"
        )
        area_data = city_data[city_data['neighborhood'] == neighborhood]
        if len(area_data) < 5:
            st.caption(f"Only {len(area_data)} listing(s) here, so the estimate is less certain.")

        st.markdown("**Market Context**")
        median_price_city = city_data['price'].median()
        median_sqm_city = city_data['price_per_sqm'].median()

        st.metric("City Median Price", f"₱{median_price_city:,.0f}")
        st.metric("City Median Price/sqm", f"₱{median_sqm_city:,.0f}")

    # ====================================================================
    # MAKE PREDICTION
    # ====================================================================
    if st.button("🔮 Predict Price"):
        listing = pd.DataFrame([{
            'bedrooms': bedrooms,
            'bathrooms': bathrooms,
            'floor_area': floor_area,
            'city': city,
            'neighborhood': neighborhood,
            'latitude': area_data['latitude'].median(),
            'longitude': area_data['longitude'].median(),
            'has_pool': int(has_pool),
            'has_gym': int(has_gym),
            'has_parking': int(has_parking),
            'has_balcony': int(has_balcony),
        }])
        price_pred = float(np.exp(model.predict(build_features(listing))[0]))
        low, high = (price_pred * r for r in bundle['range'])

        # Display result
        st.success("✅ Prediction complete!")

        pred_col1, pred_col2, pred_col3 = st.columns(3)

        with pred_col1:
            st.metric(
                "Estimated Price",
                f"₱{price_pred:,.0f}",
                delta=f"{((price_pred/median_price_city - 1) * 100):+.1f}% vs city median"
            )

        with pred_col2:
            price_per_sqm_pred = price_pred / floor_area
            st.metric(
                "Price per sqm",
                f"₱{price_per_sqm_pred:,.0f}"
            )

        with pred_col3:
            st.metric(
                "Likely Range",
                f"₱{low/1e6:.1f}M - ₱{high/1e6:.1f}M",
                help="About 8 in 10 test listings were priced inside their range"
            )

        # Comparison with city stats
        st.markdown("---")
        st.subheader("Market Comparison")

        comparison_col1, comparison_col2 = st.columns(2)

        with comparison_col1:
            st.write(f"**Your Property**: ₱{price_pred:,.0f}")
            st.write(f"**City Median**: ₱{median_price_city:,.0f}")

            if price_pred > median_price_city:
                diff = price_pred - median_price_city
                pct = (diff / median_price_city) * 100
                st.write(f"**Premium**: +₱{diff:,.0f} ({pct:.1f}% above median)")
            else:
                diff = median_price_city - price_pred
                pct = (diff / median_price_city) * 100
                st.write(f"**Discount**: -₱{diff:,.0f} ({pct:.1f}% below median)")

        with comparison_col2:
            fig, ax = plt.subplots(figsize=(8, 4))
            colors = ['#FF6B6B', '#4ECDC4']
            prices = [price_pred, median_price_city]
            labels = ['Your Property', 'City Median']
            bars = ax.bar(labels, prices, color=colors, alpha=0.8, edgecolor='black', linewidth=2)

            ax.set_ylabel('Price (₱)', fontsize=12, fontweight='bold')
            ax.set_title(f'Price Comparison in {city}', fontsize=14, fontweight='bold')
            ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₱{x/1e6:.1f}M' if x >= 1e6 else f'₱{x/1e3:.0f}K'))

            # Add value labels on bars
            for bar, price in zip(bars, prices):
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'₱{price:,.0f}',
                       ha='center', va='bottom', fontweight='bold', fontsize=11)

            ax.grid(axis='y', alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig)

# ============================================================================
# PAGE 2: DATA EXPLORER
# ============================================================================
elif page == "📊 Data Explorer":
    st.title("📊 Data Explorer")
    st.markdown("Explore patterns in Metro Manila condo market")

    tab1, tab2, tab3, tab4 = st.tabs([
        "📈 Price Distribution",
        "🏙️ By City",
        "📏 By Size",
        "🔗 Correlations"
    ])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:
            fig, ax = plt.subplots(figsize=(10, 6))
            ax.hist(df['price']/1e6, bins=40, color='#4ECDC4', alpha=0.8, edgecolor='black')
            ax.set_xlabel('Price (₱ Millions)', fontsize=11, fontweight='bold')
            ax.set_ylabel('Number of Listings', fontsize=11, fontweight='bold')
            ax.set_title('Price Distribution', fontsize=13, fontweight='bold')
            ax.grid(axis='y', alpha=0.3)
            st.pyplot(fig)

        with col2:
            stats = df['price'].describe()
            st.metric("Average Price", f"₱{stats['mean']:,.0f}")
            st.metric("Median Price", f"₱{stats['50%']:,.0f}")
            st.metric("Price Range", f"₱{stats['min']:,.0f} - ₱{stats['max']:,.0f}")
            st.metric("Standard Dev", f"₱{stats['std']:,.0f}")

    with tab2:
        city_stats = df.groupby('city').agg({
            'price': ['count', 'median', 'mean'],
            'floor_area': 'median'
        }).round(0)

        city_stats.columns = ['Count', 'Median Price', 'Mean Price', 'Median Area']
        city_stats = city_stats.sort_values('Median Price', ascending=False)

        fig, ax = plt.subplots(figsize=(12, 6))
        city_stats['Median Price'].plot(kind='barh', ax=ax, color='#FF6B6B', alpha=0.8, edgecolor='black')
        ax.set_xlabel('Median Price (₱)', fontsize=11, fontweight='bold')
        ax.set_title('Median Price by City', fontsize=13, fontweight='bold')
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₱{x/1e6:.1f}M'))
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

        st.dataframe(city_stats)

    with tab3:
        df['size_label'] = pd.cut(
            df['floor_area'],
            bins=[0, 30, 50, 80, 120, 500],
            labels=['Micro\n<30sqm', 'Small\n30-50sqm', 'Medium\n50-80sqm', 'Large\n80-120sqm', 'Luxury\n>120sqm']
        )

        fig, ax = plt.subplots(figsize=(10, 6))
        df.boxplot(column='price', by='size_label', ax=ax)
        ax.set_ylabel('Price (₱)', fontsize=11, fontweight='bold')
        ax.set_xlabel('Property Size', fontsize=11, fontweight='bold')
        ax.set_title('Price by Property Size', fontsize=13, fontweight='bold')
        plt.suptitle('')  # Remove automatic title
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'₱{x/1e6:.1f}M' if x >= 1e6 else f'₱{x/1e3:.0f}K'))
        ax.grid(axis='y', alpha=0.3)
        plt.tight_layout()
        st.pyplot(fig)

    with tab4:
        numeric_cols = ['price', 'floor_area', 'bedrooms', 'bathrooms', 'price_per_sqm',
                       'dist_to_nearest_cbd']

        with_distance = df.assign(
            dist_to_nearest_cbd=build_features(df)['dist_to_nearest_cbd'])
        corr_matrix = with_distance[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0,
                   square=True, ax=ax, cbar_kws={'label': 'Correlation'})
        ax.set_title('Feature Correlation Matrix', fontsize=13, fontweight='bold')
        plt.tight_layout()
        st.pyplot(fig)

# ============================================================================
# PAGE 3: MODEL INSIGHTS
# ============================================================================
elif page == "📈 Model Insights":
    st.title("📈 Model Performance & Insights")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Test R²", f"{test['r2_log']:.2f}", help="On log price. 1.0 is perfect.")

    with col2:
        st.metric("Typical Error", f"{test['median_pct_error']:.0%}",
                  help="Half of the test listings were closer than this")

    with col3:
        st.metric("Mean Error", f"₱{test['mae']/1e6:.1f}M",
                  help="Pulled up by a few very expensive condos")

    with col4:
        st.metric("Simple Rule's Error", f"{bundle['baseline']['median_pct_error']:.0%}",
                  help="Floor area x the city's median price per sqm")

    st.markdown("---")

    st.subheader("Feature Importance")
    st.markdown("How much the test score drops when each input is shuffled:")

    importance_df = bundle['importance'].head(10).rename_axis('Feature').reset_index(name='Importance')

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(range(len(importance_df)), importance_df['Importance'], color='#4ECDC4', alpha=0.8, edgecolor='black')
    ax.set_yticks(range(len(importance_df)))
    ax.set_yticklabels(importance_df['Feature'])
    ax.set_xlabel('Importance Score', fontsize=11, fontweight='bold')
    ax.set_title('Top 10 Features by Importance', fontsize=13, fontweight='bold')
    ax.invert_yaxis()
    ax.grid(axis='x', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("---")
    st.subheader("How It Was Tested")
    st.markdown(f"""
    - Tested on **{bundle['n_test']} listings** the model never saw, after training on {bundle['n_train']}.
    - Repeated ads of the same unit were kept together, so the model was never tested on a copy.
    - Price per sqm is **not** an input, because price per sqm x floor area is the price itself.
    - Prices are **asking prices**, not final sale prices.
    """)

# ============================================================================
# PAGE 4: ABOUT
# ============================================================================
elif page == "ℹ️ About":
    st.title("ℹ️ About This Project")

    st.markdown(f"""
    ## Philippine Property Price Estimator

    An end-to-end machine learning project that estimates condo asking prices in Metro Manila.

    ### 📊 Dataset
    - **Source**: Lamudi.com.ph
    - **Listings**: {len(df):,} cleaned condo listings in {df['city'].nunique()} cities
    - **Cities**: {', '.join(sorted(df['city'].unique()))}

    ### 🔧 Tech Stack
    - **Web Scraping**: Playwright, BeautifulSoup4
    - **Data Processing**: Pandas, NumPy
    - **Modeling**: Scikit-learn Gradient Boosting
    - **Dashboard**: Streamlit

    ### 📈 Performance on Unseen Listings
    - **R²**: {test['r2_log']:.2f} on log price
    - **Typical (median) error**: {test['median_pct_error']:.0%}

    ### ⚠️ Limits
    - Estimates are for learning, not for investment decisions.
    - Expensive condos and areas with few listings are harder to estimate.
    - Building age, floor level, view and furnishing are not included.

    [GitHub Repo](https://github.com/alexis-aquino/Philippine-property-price-estimator)
    """)

# ============================================================================
# FOOTER
# ============================================================================
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #666; font-size: 12px;'>"
    "Philippine Property Price Estimator | Built with Streamlit | "
    f"Gradient Boosting (test R² = {test['r2_log']:.2f})"
    "</div>",
    unsafe_allow_html=True
)
