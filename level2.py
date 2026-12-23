import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams['figure.dpi'] = 120
FIG = 'figs/'

df = pd.read_csv('cleaned_dataset.csv')

print("="*70)
print("LEVEL 2 - TASK 1: TABLE BOOKING AND ONLINE DELIVERY")
print("="*70)

table_booking_pct = (df['Has Table booking'] == 'Yes').mean() * 100
online_delivery_pct = (df['Has Online delivery'] == 'Yes').mean() * 100
print(f"\nPercentage of restaurants offering Table Booking: {table_booking_pct:.2f}%")
print(f"Percentage of restaurants offering Online Delivery: {online_delivery_pct:.2f}%")

avg_rating_booking = df.groupby('Has Table booking')['Aggregate rating'].mean()
print("\nAverage rating: with vs without table booking:")
print(avg_rating_booking)

avg_rating_delivery = df.groupby('Has Online delivery')['Aggregate rating'].mean()
print("\nAverage rating: with vs without online delivery:")
print(avg_rating_delivery)

delivery_by_price = pd.crosstab(df['Price range'], df['Has Online delivery'], normalize='index') * 100
print("\nOnline delivery availability (%) by price range:")
print(delivery_by_price)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
axes[0].pie([table_booking_pct, 100-table_booking_pct], labels=['Yes','No'],
            autopct='%1.1f%%', colors=['#4C72B0','#DDDDDD'])
axes[0].set_title('Table Booking Availability')

avg_rating_booking.plot(kind='bar', ax=axes[1], color=['#C44E52','#55A868'])
axes[1].set_title('Avg Rating: Table Booking Yes/No')
axes[1].set_ylabel('Average Aggregate Rating')

delivery_by_price['Yes'].plot(kind='bar', ax=axes[2], color='#8172B2')
axes[2].set_title('Online Delivery % by Price Range')
axes[2].set_ylabel('% Offering Online Delivery')
axes[2].set_xlabel('Price Range')
plt.tight_layout()
plt.savefig(FIG+'l2t1_booking_delivery.png')
plt.close()

print("\n" + "="*70)
print("LEVEL 2 - TASK 2: PRICE RANGE ANALYSIS")
print("="*70)

most_common_price = df['Price range'].mode()[0]
price_counts = df['Price range'].value_counts().sort_index()
print("\nPrice range counts:")
print(price_counts)
print(f"\nMost common price range: {most_common_price}")

avg_rating_by_price = df.groupby('Price range')['Aggregate rating'].mean()
print("\nAverage rating by price range:")
print(avg_rating_by_price)

# color representing highest avg rating
rating_color_map = df.groupby('Price range')['Rating color'].agg(lambda x: x.value_counts().idxmax())
highest_price = avg_rating_by_price.idxmax()
highest_color = rating_color_map[highest_price]
print(f"\nPrice range with highest average rating: {highest_price} (avg={avg_rating_by_price[highest_price]:.2f})")
print(f"Most common Rating color for that price range: {highest_color}")

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
price_counts.plot(kind='bar', ax=axes[0], color='#4C72B0')
axes[0].set_title('Restaurant Count by Price Range')
axes[0].set_xlabel('Price Range')

avg_rating_by_price.plot(kind='bar', ax=axes[1], color='#DD8452')
axes[1].set_title('Average Rating by Price Range')
axes[1].set_xlabel('Price Range')
plt.tight_layout()
plt.savefig(FIG+'l2t2_price_range.png')
plt.close()

print("\n" + "="*70)
print("LEVEL 2 - TASK 3: FEATURE ENGINEERING")
print("="*70)

df['Name Length'] = df['Restaurant Name'].str.len()
df['Address Length'] = df['Address'].str.len()
df['Has Table Booking (encoded)'] = (df['Has Table booking'] == 'Yes').astype(int)
df['Has Online Delivery (encoded)'] = (df['Has Online delivery'] == 'Yes').astype(int)

print("\nNew features created: 'Name Length', 'Address Length',")
print("'Has Table Booking (encoded)', 'Has Online Delivery (encoded)'")
print("\nSample:")
print(df[['Restaurant Name','Name Length','Address Length',
          'Has Table Booking (encoded)','Has Online Delivery (encoded)']].head())

df.to_csv('featured_dataset.csv', index=False)
print("\nSaved engineered dataset -> featured_dataset.csv")

print("\nLEVEL 2 COMPLETE. Figures saved in figs/")
