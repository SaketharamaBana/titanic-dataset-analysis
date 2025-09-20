import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

df = pd.read_csv('C:\\Users\\banas\\OneDrive\\Desktop\\my works\\titanic\\Titanic-Dataset.csv')
df.columns = df.columns.str.lower()  # Standardize column names to lowercase

print("shape of dataset ",df.shape)
print("\n data types \n",df.dtypes)
print("\nMissing values \n",df.isnull().sum())
print("\nStatistical summary \n",df.describe())

if "age" in df.columns:
    df["age"].fillna(df["age"].mean(), inplace=True)
if "embarked" in df.columns and df["embarked"].isnull().any():
    df["embarked"].fillna(df["embarked"].mode()[0], inplace=True)
if "cabin" in df.columns:
    df.drop("cabin", axis=1, inplace=True)

#visualizations
sns.set(style="whitegrid")

if "survived" in df.columns:
    plt.figure(figsize=(8,6))
    sns.countplot(x='survived', data=df, palette='Set2')
    plt.title('Survival Count')
    plt.show()

if "sex" in df.columns and "survived" in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x="sex", hue="survived", data=df, palette="pastel")
    plt.title("Survival by Gender")
    plt.show()

if "age" in df.columns and "survived" in df.columns:
    plt.figure(figsize=(8,5))
    sns.histplot(data=df, x="age", hue="survived", bins=30, multiple="stack", palette="coolwarm")
    plt.title("Age Distribution by Survival")
    plt.show()

if "pclass" in df.columns and "survived" in df.columns:
    plt.figure(figsize=(6,4))
    sns.countplot(x="pclass", hue="survived", data=df, palette="muted")
    plt.title("Survival by Passenger Class")
    plt.show()

if "fare" in df.columns and "survived" in df.columns:
    plt.figure(figsize=(8,5))
    sns.boxplot(x="survived", y="fare", data=df, palette="Set3")
    plt.title("Fare vs Survival")
    plt.show()

# -------------------------------
# Step 4: Correlation Analysis
# -------------------------------
plt.figure(figsize=(10,6))
sns.heatmap(df.corr(numeric_only=True), annot=True, cmap="coolwarm", linewidths=0.5)
plt.title("Correlation Heatmap")
plt.show()

# -------------------------------
# Step 5: Pairplot for quick patterns
# -------------------------------
cols_for_pairplot = [col for col in ["survived", "age", "fare", "pclass"] if col in df.columns]
if len(cols_for_pairplot) > 1:
    sns.pairplot(df[cols_for_pairplot], hue="survived" if "survived" in cols_for_pairplot else None, palette="husl")
    plt.show()