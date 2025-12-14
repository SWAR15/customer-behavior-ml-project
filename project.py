import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

df = pd.read_csv("E-commerce Customer Behavior - Sheet1.csv")
print(df.head())

print(df.info())
print(df.describe())

df = df.dropna()

label = LabelEncoder()
for col in df.select_dtypes(include="object").columns:
    df[col] = label.fit_transform(df[col])

print(df.head())

plt.figure(figsize=(10, 6))
sns.heatmap(df.corr(), annot=True)
plt.title("Correlation Heatmap")
plt.show()

target = "Total Spend"

X = df.drop(target, axis=1)
y = df[target]

X_train, X_test, Y_train, Y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, Y_train)

predictions = model.predict(X_test)

print("MAE:", mean_absolute_error(Y_test, predictions))
print("R2 Score:", r2_score(Y_test, predictions))

print("Actual:", Y_test.iloc[0])
print("Predicted:", predictions[0])

print("PROJECT RUN SUCCESSFULLY!")
