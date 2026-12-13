import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn import metrics
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split

dataframe = pd.read_csv("iris.csv")
print(dataframe.head())
print(dataframe.tail())
print(dataframe.shape)
print(dataframe.info())

plt.scatter(dataframe["sepal_length"],dataframe["species"])
plt.show()