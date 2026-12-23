import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

plt.rcParams['figure.dpi'] = 120
FIG = 'figs/'

df = pd.read_csv('featured_dataset.csv')
# drop rows where rating is 0 (not yet rated) - these have 'White'/'Not rated', excluding
# them for modeling is a standard preprocessing choice but we'll keep and note it.
model_df = df.copy()

print("="*70)
print("LEVEL 3 - TASK 1: PREDICTIVE MODELING")
print("="*70)

features = ['Average Cost for two', 'Price range', 'Votes',
            'Has Table Booking (encoded)', 'Has Online Delivery (encoded)',
            'Name Length', 'Address Length']
X = model_df[features]
y = model_df['Aggregate rating']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=200, max_depth=12, random_state=42)
}

results = []
for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    results.append({'Model': name, 'MAE': mae, 'RMSE': rmse, 'R2': r2})
    print(f"\n{name}: MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.3f}")

results_df = pd.DataFrame(results).set_index('Model')
print("\nModel comparison:")
print(results_df)

best_model_name = results_df['R2'].idxmax()
print(f"\nBest performing model: {best_model_name}")

fig, ax = plt.subplots(figsize=(8,5))
results_df[['MAE','RMSE']].plot(kind='bar', ax=ax)
ax.set_title('Model Error Comparison (lower is better)')
ax.set_ylabel('Error')
plt.tight_layout()
plt.savefig(FIG+'l3t1_model_comparison.png')
plt.close()

# feature importance from random forest
rf = models['Random Forest']
importances = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
print("\nRandom Forest feature importances:")
print(importances)

fig, ax = plt.subplots(figsize=(8,5))
importances.plot(kind='barh', ax=ax, color='#55A868')
ax.invert_yaxis()
ax.set_title('Random Forest Feature Importance')
plt.tight_layout()
plt.savefig(FIG+'l3t1_feature_importance.png')
plt.close()

print("\n" + "="*70)
print("LEVEL 3 - TASK 2: CUSTOMER PREFERENCE ANALYSIS")
print("="*70)

cuisine_df = df[['Cuisines','Aggregate rating','Votes']].copy()
cuisine_df['Cuisines'] = cuisine_df['Cuisines'].str.split(', ')
cuisine_exploded = cuisine_df.explode('Cuisines')

cuisine_rating = cuisine_exploded.groupby('Cuisines')['Aggregate rating'].agg(['mean','count'])
cuisine_rating = cuisine_rating[cuisine_rating['count'] >= 30].sort_values('mean', ascending=False)
print("\nTop cuisines by average rating (min. 30 restaurants):")
print(cuisine_rating.head(10))

cuisine_votes = cuisine_exploded.groupby('Cuisines')['Votes'].sum().sort_values(ascending=False)
print("\nMost popular cuisines by total votes:")
print(cuisine_votes.head(10))

fig, axes = plt.subplots(1, 2, figsize=(14,5))
cuisine_rating.head(10)['mean'].plot(kind='barh', ax=axes[0], color='#C44E52')
axes[0].invert_yaxis()
axes[0].set_title('Top 10 Cuisines by Avg Rating (min 30 restaurants)')
axes[0].set_xlabel('Average Rating')

cuisine_votes.head(10).plot(kind='barh', ax=axes[1], color='#4C72B0')
axes[1].invert_yaxis()
axes[1].set_title('Top 10 Cuisines by Total Votes (Popularity)')
axes[1].set_xlabel('Total Votes')
plt.tight_layout()
plt.savefig(FIG+'l3t2_cuisine_preference.png')
plt.close()

print("\n" + "="*70)
print("LEVEL 3 - TASK 3: DATA VISUALIZATION")
print("="*70)

fig, axes = plt.subplots(1, 2, figsize=(13,5))
axes[0].hist(df['Aggregate rating'], bins=20, color='#4C72B0', edgecolor='white')
axes[0].set_title('Histogram of Aggregate Rating')
axes[0].set_xlabel('Aggregate Rating')

sns.boxplot(x='Rating text', y='Aggregate rating', data=df,
            order=['Not rated','Poor','Average','Good','Very Good','Excellent'], ax=axes[1])
axes[1].set_title('Rating Distribution by Rating Text Category')
axes[1].tick_params(axis='x', rotation=30)
plt.tight_layout()
plt.savefig(FIG+'l3t3_rating_hist_box.png')
plt.close()

top5_cities = df['City'].value_counts().head(5).index
city_cmp = df[df['City'].isin(top5_cities)]
fig, ax = plt.subplots(figsize=(9,5))
sns.barplot(x='City', y='Aggregate rating', data=city_cmp, ax=ax, estimator=np.mean, errorbar=None)
ax.set_title('Average Rating Comparison Across Top 5 Cities')
plt.tight_layout()
plt.savefig(FIG+'l3t3_city_rating_comparison.png')
plt.close()

fig, axes = plt.subplots(1, 2, figsize=(13,5))
sns.scatterplot(x='Votes', y='Aggregate rating', data=df, alpha=0.3, ax=axes[0], s=15)
axes[0].set_title('Votes vs Aggregate Rating')
axes[0].set_xscale('log')

sns.boxplot(x='Price range', y='Aggregate rating', data=df, ax=axes[1])
axes[1].set_title('Price Range vs Aggregate Rating')
plt.tight_layout()
plt.savefig(FIG+'l3t3_feature_target_relationship.png')
plt.close()

print("\nGenerated visualizations: rating histogram, box plots by rating category,")
print("city comparison bar chart, votes-vs-rating scatter, price-range-vs-rating box plot.")

print("\nLEVEL 3 COMPLETE. Figures saved in figs/")
