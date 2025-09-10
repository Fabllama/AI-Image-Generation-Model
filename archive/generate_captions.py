import pandas as pd

# Load and save with enforced UTF-8 encoding
df = pd.read_csv('data/data.csv', encoding='utf-8', engine='python')
df.to_csv('data/data_utf8.csv', index=False, encoding='utf-8')
