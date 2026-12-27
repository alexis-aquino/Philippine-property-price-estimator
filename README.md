# Philippine Property Price Predictor

A machine learning project that predicts condo prices in Metro Manila using data scraped from Lamudi.com.ph.

## Project Status
✅ **Complete** — All phases finished including interactive Streamlit dashboard

## Dataset
- 1,380 cleaned condo listings from Metro Manila
- Scraped from Lamudi.com.ph using Playwright
- Features: price, floor area, bedrooms, bathrooms, city, coordinates, price per sqm
- Coverage: 13 cities (Las Piñas, Makati, Mandaluyong, Manila, Marikina, Muntinlupa, Parañaque, Pasay, Pasig, Pateros, Quezon City, San Juan, Taguig)

## Tech Stack
- Scraping: Playwright, BeautifulSoup4
- Data: Pandas, NumPy
- Modeling: Scikit-learn Gradient Boosting
- Dashboard: Streamlit
- Visualization: Matplotlib, Seaborn

## Project Structure
```
philippine-property-price-estimator/
├── app.py                      # Streamlit interactive dashboard
├── train_model.py              # Model training and evaluation
├── property_features.py        # Features shared by training and the app
├── tests/                      # Automated tests
├── feature_engineering.py      # Exploratory features (not used by the model)
├── clean_data.py               # Outlier removal
├── fill_missing.py             # Imputation + feature creation
├── day1_fetch.py               # Initial requests test
├── day1_playwright.py          # Final Playwright scraper
├── scrape_listings.py          # 50-page listing scraper
├── scrape_prices.py            # Individual listing price scraper
├── audit.py                    # Dataset auditing
├── model.pkl                   # Trained model (created on first run)
├── lamudi_modeling_ready.csv   # Cleaned dataset
├── lamudi_features.csv         # Exploratory feature dataset
├── requirements.txt            # Python dependencies
└── README.md
```

## Results
- ✅ Scraped 1,500 listings across 50 pages
- ✅ 96.3% price extraction rate
- ✅ 1,380 clean rows after outlier removal
- ✅ 0 null values in final dataset
- ✅ Test R² of 0.87 (log price) on listings the model never saw
- ✅ Typical (median) error of about 20%
- ✅ Interactive Streamlit dashboard for predictions

## Quick Start

### Installation
```bash
pip install -r requirements.txt
```

### Run the Dashboard
```bash
streamlit run app.py
```

Then open your browser to `http://localhost:8501`

### Train the Model
```bash
python train_model.py
```

### Run the Tests
```bash
python -m pytest
```

## Dashboard Features

### 🎯 Price Predictor
- Input property details (bedrooms, bathrooms, floor area)
- Select location and amenities
- Get instant price prediction with market comparison

### 📊 Data Explorer
- Price distribution analysis
- City-wise price comparison
- Property size analysis
- Feature correlation heatmap

### 📈 Model Insights
- Model performance metrics
- Feature importance ranking
- Key findings and statistics

### ℹ️ About
- Project overview
- Dataset information
- Technical details

## Model Performance
Measured on 282 listings that were kept out of training:

| Metric | Simple rule* | This model |
|--------|------|------|
| R² (log price) | 0.77 | **0.87** |
| R² (pesos) | 0.67 | **0.89** |
| Median error | 24.0% | **19.7%** |
| Mean absolute error | ₱8.0M | **₱4.9M** |

*Floor area x the city's median price per sqm.

The mean error is much larger than the typical error because the data includes condos of up to ₱200M.

### A data leak I fixed
An earlier version reported R² = 0.9936. That score was not real: `price_per_sqm` was an input, and
`price_per_sqm x floor_area` is the price itself. This version:
- uses only details known before the price
- keeps repeated ads of the same unit on one side of the train/test split
- compares the model with a simple rule, not only with zero

## Key Insights
- **Floor area** is by far the strongest predictor
- **Location** (coordinates, distance to business districts, neighborhood) comes next
- Amenities mentioned in the ad add very little

## Limitations
- Prices are asking prices from Lamudi, not final sale prices
- Building age, floor level, view and furnishing are not included
- Areas with few listings are less reliable

## Future Enhancements
- Real-time price scraping updates
- Market trend analysis & forecasting
- Investment portfolio analysis tools
- REST API endpoint
- Price prediction alerts
- Neighborhood-level analysis

## Requirements
- Python 3.8+
- pandas >= 1.5.0
- numpy >= 1.21.0
- scikit-learn >= 1.2.0
- matplotlib >= 3.5.0
- seaborn >= 0.12.0
- streamlit >= 1.28.0
- geopy >= 2.2.0

## Development
Built using:
- Playwright for modern web scraping
- BeautifulSoup4 for HTML parsing
- Scikit-learn for machine learning
- Streamlit for rapid dashboard development

## Notes
- Price predictions are estimates based on historical data
- Model was trained on June 2026 market data
- For investment decisions, consult with real estate professionals
- Prices fluctuate based on market conditions

---

**Built with ❤️ for the Philippine real estate market**

This project demonstrates a complete ML pipeline: data collection → cleaning → feature engineering → modeling → deployment.
