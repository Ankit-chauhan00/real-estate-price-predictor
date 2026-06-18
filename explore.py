#provide pre stored dataset
from sklearn.datasets import fetch_california_housing

#Pandas is one of the most important Python libraries for working with tables, CSV files, Excel files, and data analysis.
import pandas as pd

# fetching the data
data = fetch_california_housing()

dataFrames = pd.DataFrame(data.data, columns=data.feature_names)

dataFrames["Price"] = data.target

print("Shape", dataFrames.shape)
print(dataFrames.head())
print(dataFrames.describe())