import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# --- 0. Setup ---
# Set the name of your uploaded file. Ensure this file is in the same folder as your script.
file_name = "diabetes.csv"

# Load the dataset
df = pd.read_csv(file_name)

# --- 1. Descriptive Statistics ---
print("--- Descriptive Statistics (Min, Max, Mean, Std Dev) ---")
descriptive_stats = df.describe().loc[['mean', 'std', 'min', 'max']]
# Using .to_markdown() for clear console output
print(descriptive_stats.to_markdown(numalign="left", stralign="left"))

# --- 2. Min-Max Normalization [0, 1] ---
# Initialize the MinMaxScaler
scaler = MinMaxScaler(feature_range=(0, 1))

# Apply scaler to all columns
df_normalized = pd.DataFrame(scaler.fit_transform(df), columns=df.columns)

print("\n--- Head of Min-Max Normalized Data ---")
print(df_normalized.head().to_markdown(index=False, numalign="left", stralign="left"))

# Save the normalized data
normalized_file_name = "diabetes_normalized.csv"
df_normalized.to_csv(normalized_file_name, index=False)
print(f"\nSaved normalized data to {normalized_file_name}")

# --- 3. Generate Visualizations (Box Plots, Heatmap, Bar Graph) ---

# --- Box Plots ---
plt.figure(figsize=(18, 12))
df.plot(kind='box', subplots=True, layout=(3, 3), sharex=False, sharey=False, figsize=(15, 10))
plt.suptitle('Box Plots for All Features', y=1.02)
plt.tight_layout()
plt.savefig('diabetes_box_plots.png')
plt.close() # Close plot 1

# --- Correlation Heatmap Matrix ---
correlation_matrix = df.corr()
plt.figure(figsize=(10, 8))
sns.heatmap(correlation_matrix, annot=True, fmt=".2f", cmap='coolwarm', linewidths=.5)
plt.title('Correlation Heatmap of Features')
plt.savefig('diabetes_correlation_heatmap.png')
plt.close() # Close plot 2


# --- Outcome Bar Graph ---
plt.figure(figsize=(7, 5))
# Calculate value counts and sort by index (0 then 1) before plotting
df['Outcome'].value_counts().sort_index().plot(kind='bar', color=['skyblue', 'salmon'])
plt.title('Count of Diabetes Outcome (0: No Diabetes, 1: Diabetes)')
plt.xlabel('Outcome')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.savefig('diabetes_outcome_bar_graph.png')
plt.close() # Close plot 3

# Display all saved plots in the IDE's viewer
# plt.show() is commented out because in many modern Spyder configurations,
# plots will appear automatically in the "Plots" pane after saving.
# Uncomment the line below if you want the plots to pop up in separate windows.
# plt.show()