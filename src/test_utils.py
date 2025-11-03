from utils import save_pickle, load_pickle, save_df_csv, load_df_csv
import pandas as pd
import os

# Create sample data
sample_dict = {"name": "Alice", "age": 25, "city": "New York"}
sample_df = pd.DataFrame({
    "Name": ["Alice", "Bob", "Charlie"],
    "Age": [25, 30, 35],
    "City": ["New York", "Los Angeles", "Chicago"]
})

# Paths to save files
pickle_path = "test_data/sample.pkl"
csv_path = "test_data/sample.csv"

# Ensure directory exists
os.makedirs("test_data", exist_ok=True)

# ---- Test Pickle ----
save_pickle(sample_dict, pickle_path)
loaded_dict = load_pickle(pickle_path)
print("Pickle test:", loaded_dict)

# ---- Test CSV ----
save_df_csv(sample_df, csv_path)
loaded_df = load_df_csv(csv_path)
print("\nCSV test:")
print(loaded_df)
