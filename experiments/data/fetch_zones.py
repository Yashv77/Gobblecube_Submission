import urllib.request
import zipfile
import io
import pandas as pd
import geopandas as gpd
from shapely.geometry import Point
import numpy as np
import pickle
from pathlib import Path

DATA_DIR = Path("data")

def get_zone_data():
    url = "https://d37ci6vzurychx.cloudfront.net/misc/taxi_zones.zip"
    print(f"Downloading {url}...")
    with urllib.request.urlopen(url) as response:
        with zipfile.ZipFile(io.BytesIO(response.read())) as z:
            z.extractall(DATA_DIR / "taxi_zones")
    
    # Read shapefile
    print("Reading shapefile and calculating centroids...")
    gdf = gpd.read_file(DATA_DIR / "taxi_zones" / "taxi_zones" / "taxi_zones.shp")
    
    # Convert to standard lat/lon projection (WGS84 - EPSG:4326)
    # The original shapefile is usually in EPSG:2263 (NAD83 / New York Long Island (ftUS))
    gdf = gdf.to_crs(epsg=4326)
    
    # Calculate centroids
    gdf['centroid'] = gdf.geometry.centroid
    gdf['lon'] = gdf.centroid.x
    gdf['lat'] = gdf.centroid.y
    
    # Save a clean lookup DataFrame
    zones_df = gdf[['LocationID', 'borough', 'zone', 'lat', 'lon']].copy()
    zones_df.to_csv(DATA_DIR / "zone_centroids.csv", index=False)
    
    print(f"Saved {len(zones_df)} zone centroids to zone_centroids.csv")
    
    # Pre-calculate haversine distances for all pairs
    print("Calculating distance matrix...")
    n_zones = 265
    dist_matrix = np.zeros((n_zones + 1, n_zones + 1), dtype=np.float32)
    
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371.0 # Earth radius in km
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        return R * c

    for i, row_i in zones_df.iterrows():
        id_i = row_i['LocationID']
        if id_i > 265: continue
        for j, row_j in zones_df.iterrows():
            id_j = row_j['LocationID']
            if id_j > 265: continue
            
            dist = haversine(row_i['lat'], row_i['lon'], row_j['lat'], row_j['lon'])
            dist_matrix[id_i, id_j] = dist
            
    with open(DATA_DIR / "dist_matrix.pkl", "wb") as f:
        pickle.dump(dist_matrix, f)
        
    print("Saved distance matrix to dist_matrix.pkl")

if __name__ == "__main__":
    get_zone_data()
