import pandas as pd
from pathlib import Path

path = Path(__file__).resolve().parent / "data" / "cleaned_churn_data.csv"
print(path)
df = pd.read_csv(path)
print(df.columns.tolist())
print(df.dtypes.to_dict())
print(df.head(1).to_dict(orient="records"))
