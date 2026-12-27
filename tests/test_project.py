import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from property_features import FEATURES, add_listing_columns, build_features, listing_groups
from train_model import DATA_FILE

PAGES = ["🎯 Price Predictor", "📊 Data Explorer", "📈 Model Insights", "ℹ️ About"]


@pytest.fixture(scope="module")
def listings():
    return add_listing_columns(pd.read_csv(DATA_FILE))


def test_no_price_information_in_features(listings):
    assert not [f for f in FEATURES if "price" in f]
    changed = listings.assign(price=1.0, price_per_sqm=1.0)
    pd.testing.assert_frame_equal(build_features(listings), build_features(changed))


def test_repeated_ads_share_a_group(listings):
    groups = pd.Series(listing_groups(listings), index=listings.index)
    assert groups.groupby(listings["description"]).nunique().max() == 1


@pytest.mark.parametrize("page", PAGES)
def test_every_page_opens(page):
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    app.sidebar.radio[0].set_value(page).run()
    assert not app.exception


def test_bigger_unit_costs_more():
    def estimate(area):
        app = AppTest.from_file("../app.py", default_timeout=60).run()
        app.number_input[0].set_value(area)
        app.button[0].click().run()
        assert not app.exception
        value = next(m.value for m in app.metric if m.label == "Estimated Price")
        return float(value.replace("₱", "").replace(",", ""))
    small, large = estimate(30), estimate(120)
    assert 1_000_000 < small < large < 200_000_000
