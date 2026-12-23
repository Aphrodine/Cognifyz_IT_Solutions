import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 120
FIG = 'figs/'

df = pd.read_csv('Dataset_.csv')

print("="*70)
print("LEVEL 1 - TASK 1: DATA EXPLORATION AND PREPROCESSING")
print("="*70)

print(f"\nRows: {df.shape[0]}, Columns: {df.shape[1]}")

missing = df.isnull().sum()
missing = missing[missing > 0]
print("\nMissing values per column:")
print(missing)

# Handle missing values: 'Cuisines' has 9 missing -> fill with 'Not Specified'
df['Cuisines'] = df['Cuisines'].fillna('Not Specified')
print("\nAfter handling: missing values in Cuisines ->", df['Cuisines'].isnull().sum())

# Data type conversion check
print("\nData types:")
print(df.dtypes)
# Has Table booking / Has Online delivery / Is delivering now are Yes/No strings - fine as categorical
# Price range, Country Code are categorical-like ints - keep as is but note
print("\nNo further type conversions strictly required; Yes/No fields are categorical strings,")
print("Price range/Country Code are categorical codes stored as int64.")

# Target variable distribution
print("\nAggregate rating distribution:")
print(df['Aggregate rating'].describe())

rating_counts = df['Aggregate rating'].value_counts().sort_index()
zero_ratings = (df['Aggregate rating'] == 0).sum()
print(f"\nRestaurants with 0.0 rating (not yet rated): {zero_ratings} ({zero_ratings/len(df)*100:.1f}%)")

rating_text_counts = df['Rating text'].value_counts()
print("\nRating text (class) distribution:")
print(rating_text_counts)
print("\n-> Class imbalance observed: 'Not rated' and 'Excellent' are minority classes,")
print("   while 'Average'/'Good' dominate the mid-range ratings.")

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].hist(df['Aggregate rating'], bins=20, color='#4C72B0', edgecolor='white')
axes[0].set_title('Distribution of Aggregate Rating')
axes[0].set_xlabel('Aggregate Rating')
axes[0].set_ylabel('Count')

rating_text_counts.plot(kind='bar', ax=axes[1], color='#DD8452')
axes[1].set_title('Rating Text Class Distribution (Class Imbalance)')
axes[1].set_xlabel('Rating Text')
axes[1].set_ylabel('Count')
plt.tight_layout()
plt.savefig(FIG+'l1t1_target_distribution.png')
plt.close()

df.to_csv('cleaned_dataset.csv', index=False)
print("\nSaved cleaned dataset -> cleaned_dataset.csv")

print("\n" + "="*70)
print("LEVEL 1 - TASK 2: DESCRIPTIVE ANALYSIS")
print("="*70)

num_cols = ['Average Cost for two', 'Price range', 'Aggregate rating', 'Votes', 'Longitude', 'Latitude']
desc = df[num_cols].describe().T
desc['median'] = df[num_cols].median()
print("\nStatistical summary of numerical columns:")
print(desc)

print("\nCountry Code distribution (top 10):")
print(df['Country Code'].value_counts().head(10))

print("\nCity distribution (top 10):")
top_cities = df['City'].value_counts().head(10)
print(top_cities)

# Cuisines: explode multi-cuisine strings
cuisines_series = df['Cuisines'].str.split(', ').explode()
top_cuisines = cuisines_series.value_counts().head(10)
print("\nTop 10 cuisines (by frequency of restaurants offering them):")
print(top_cuisines)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
top_cities.plot(kind='barh', ax=axes[0], color='#55A868')
axes[0].invert_yaxis()
axes[0].set_title('Top 10 Cities by Number of Restaurants')
axes[0].set_xlabel('Number of Restaurants')

top_cuisines.plot(kind='barh', ax=axes[1], color='#C44E52')
axes[1].invert_yaxis()
axes[1].set_title('Top 10 Cuisines by Number of Restaurants')
axes[1].set_xlabel('Number of Restaurants')
plt.tight_layout()
plt.savefig(FIG+'l1t2_top_cities_cuisines.png')
plt.close()

print("\n" + "="*70)
print("LEVEL 1 - TASK 3: GEOSPATIAL ANALYSIS")
print("="*70)

plt.figure(figsize=(10, 6))
sc = plt.scatter(df['Longitude'], df['Latitude'], c=df['Aggregate rating'],
                  cmap='RdYlGn', s=6, alpha=0.6)
plt.colorbar(sc, label='Aggregate Rating')
plt.title('Restaurant Locations Worldwide (colored by Rating)')
plt.xlabel('Longitude')
plt.ylabel('Latitude')
plt.tight_layout()
plt.savefig(FIG+'l1t3_geo_map.png')
plt.close()

city_country_dist = df.groupby('Country Code')['Restaurant Name'].count().sort_values(ascending=False).head(10)
print("\nRestaurant distribution by Country Code (top 10):")
print(city_country_dist)

corr = df[['Longitude', 'Latitude', 'Aggregate rating']].corr()
print("\nCorrelation between location (lat/long) and Aggregate rating:")
print(corr['Aggregate rating'])
print("\n-> Correlation coefficients are close to zero, meaning raw latitude/longitude")
print("   has no strong linear relationship with rating (expected, since it's not ordinal).")
print("   However, ratings do vary meaningfully when grouped by city/country (local market effects).")

city_avg_rating = df.groupby('City')['Aggregate rating'].agg(['mean', 'count'])
city_avg_rating = city_avg_rating[city_avg_rating['count'] >= 20].sort_values('mean', ascending=False)
print("\nTop cities (with >=20 restaurants) by average rating:")
print(city_avg_rating.head(10))

fig, ax = plt.subplots(figsize=(9,5))
city_avg_rating.head(10)['mean'].plot(kind='bar', ax=ax, color='#8172B2')
ax.set_title('Top 10 Cities by Average Rating (min. 20 restaurants)')
ax.set_ylabel('Average Aggregate Rating')
plt.tight_layout()
plt.savefig(FIG+'l1t3_city_avg_rating.png')
plt.close()

print("\nLEVEL 1 COMPLETE. Figures saved in figs/")
