"""Features shared by train_model.py and app.py, so both always match.

Only information a user knows BEFORE knowing the price is allowed here.
price_per_sqm must never be a model input: price_per_sqm * floor_area = price.
"""

import numpy as np
import pandas as pd

LANDMARKS = {
    "dist_to_bgc": (14.5547, 121.0486),
    "dist_to_makati": (14.5547, 121.0244),
    "dist_to_ortigas": (14.5875, 121.0603),
}
NUMERIC = [
    "bedrooms", "bathrooms", "log_floor_area", "area_per_bedroom",
    "latitude", "longitude",
    "dist_to_bgc", "dist_to_makati", "dist_to_ortigas", "dist_to_nearest_cbd",
    "has_pool", "has_gym", "has_parking", "has_balcony",
]
CATEGORICAL = ["city", "neighborhood"]
FEATURES = NUMERIC + CATEGORICAL

AMENITY_KEYWORDS = {
    "has_pool": ["pool", "swimming"],
    "has_gym": ["gym", "fitness"],
    "has_parking": ["parking", "car park", "carpark"],
    "has_balcony": ["balcony", "terrace"],
}


def distance_km(lat, lon, landmark):
    """Great-circle (haversine) distance in kilometers."""
    lat1, lon1 = np.radians(lat), np.radians(lon)
    lat2, lon2 = np.radians(landmark[0]), np.radians(landmark[1])
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def add_listing_columns(df):
    """Read the neighborhood and amenities from a listing's title and text."""
    df = df.copy()
    df["neighborhood"] = df["name"].str.replace(
        r"^.*? For Sale in ", "", regex=True).str.strip()
    text = df["description"].fillna("").str.lower()
    for column, words in AMENITY_KEYWORDS.items():
        df[column] = text.apply(lambda t: int(any(w in t for w in words)))
    return df


def build_features(df):
    """Turn listing details into the exact columns the model expects."""
    out = df.copy()
    out["log_floor_area"] = np.log(out["floor_area"])
    out["area_per_bedroom"] = out["floor_area"] / out["bedrooms"]
    for column, landmark in LANDMARKS.items():
        out[column] = distance_km(out["latitude"], out["longitude"], landmark)
    out["dist_to_nearest_cbd"] = out[list(LANDMARKS)].min(axis=1)
    return out[FEATURES]


def listing_groups(df):
    """Label repeated ads of the same unit, so copies stay on one side of a split.

    Two ads are linked if they share a description, or the same location,
    size and number of bedrooms.
    """
    parent = list(range(len(df)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (["description"], ["latitude", "longitude", "floor_area", "bedrooms"]):
        for rows in df.reset_index(drop=True).groupby(keys).indices.values():
            for r in rows[1:]:
                parent[find(int(r))] = find(int(rows[0]))
    return np.array([find(i) for i in range(len(df))])
