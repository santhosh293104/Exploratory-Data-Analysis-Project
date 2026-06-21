import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("employee_dirty_dataset.csv")

print("First 5 Rows")
print(df.head())

print("\nDataset Information")
print(df.info())

print("\nStatistical Summary")
print(df.describe())

print("\nMissing Values")
print(df.isnull().sum())

print("\nDuplicate Rows")
print(df.duplicated().sum())

df = df.drop_duplicates()

df["Age"] = df["Age"].fillna(df["Age"].mean())
df["Salary"] = df["Salary"].fillna(df["Salary"].median())
df["Department"] = df["Department"].fillna(df["Department"].mode()[0])

print("\nCorrelation Matrix")
print(df[["Age","Salary","Experience_Years","Performance_Score"]].corr())

plt.figure(figsize=(8,5))
plt.hist(df["Salary"], bins=10)
plt.title("Salary Distribution")
plt.xlabel("Salary")
plt.ylabel("Frequency")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.bar(df["Department"].value_counts().index,
        df["Department"].value_counts().values)
plt.title("Employees by Department")
plt.xlabel("Department")
plt.ylabel("Count")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.boxplot(df["Salary"])
plt.title("Salary Box Plot")
plt.ylabel("Salary")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,5))
plt.scatter(df["Experience_Years"], df["Salary"])
plt.title("Experience vs Salary")
plt.xlabel("Experience")
plt.ylabel("Salary")
plt.grid(True)
plt.show()

plt.figure(figsize=(8,8))
df["Department"].value_counts().plot(kind="pie", autopct="%1.1f%%")
plt.title("Department Distribution")
plt.ylabel("")
plt.show()

df.to_csv("eda_cleaned_dataset.csv", index=False)

print("\nKey Insights")
print("1. Missing values handled successfully.")
print("2. Duplicate records removed.")
print("3. Salary distribution analyzed.")
print("4. Department-wise employee distribution visualized.")
print("5. Relationship between experience and salary analyzed.")

print("\nEDA Project Completed Successfully")