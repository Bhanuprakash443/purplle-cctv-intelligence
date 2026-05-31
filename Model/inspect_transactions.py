import pandas as pd
import datetime

import os
MODEL_DIR = os.path.dirname(os.path.abspath(__file__))
BASE_DIR = os.path.dirname(MODEL_DIR)
csv_path = os.path.join(BASE_DIR, "Brigade_Bangalore_10_April_26 (1)bc6219c.csv")
print(f"Reading CSV: {csv_path}")

try:
    df = pd.read_csv(csv_path)
    # Ensure times are strings and parsed
    df['parsed_time'] = pd.to_datetime(df['order_time'], format='%H:%M:%S').dt.time
    
    # Filter for transactions around 20:00 to 20:30
    start_time = datetime.time(20, 0, 0)
    end_time = datetime.time(20, 30, 0)
    
    nearby_tx = df[(df['parsed_time'] >= start_time) & (df['parsed_time'] <= end_time)]
    print(f"\nFound {len(nearby_tx)} transactions between 20:00:00 and 20:30:00:")
    
    unique_orders = nearby_tx.drop_duplicates(subset=['order_id'])
    for idx, row in unique_orders.iterrows():
        print(f"Order ID: {row['order_id']} | Time: {row['order_time']} | Customer: {row['customer_name']} | NMV: {row['NMV']} | Items: {row['product_name'][:50]}...")
        
    print(f"\nTotal Unique Orders in this window: {len(unique_orders)}")
    print(f"Total Sales (NMV) in this window: {unique_orders['NMV'].sum():.2f}")
except Exception as e:
    print("Error parsing transactions CSV:", e)
