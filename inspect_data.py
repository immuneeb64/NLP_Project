import pandas as pd

# 1. Load the dataset locally
file_path = "data_to_be_cleansed.csv"

try:
    df = pd.read_csv(file_path)
    print("Dataset loaded successfully in VS Code!")
    print(f"Total Rows: {len(df)} | Columns: {list(df.columns)}")
    
    # 2. Preview the structure of the text columns
    print("\n--- Dataset Preview (First 3 Rows) ---")
    # Displaying specific columns dynamically based on common Kaggle formats
    print(df.head(3))
    
    # 3. Check for missing values or nulls in the text columns
    print("\n --- Missing Values Check ---")
    print(df.isnull().sum())
    
    # 4. Verify class distribution based on the 5 targets (0 to 4)
    # The description notes: 0=Stress, 1=Depression, 2=Bipolar, 3=Personality, 4=Anxiety
    # Let's find the column containing these numbers (usually 'target' or the last column)
    label_col = 'target' if 'target' in df.columns else df.columns[-1]
    
    print(f"\n--- Class Distribution (Column: '{label_col}') ---")
    print(df[label_col].value_counts().sort_index())

except FileNotFoundError:
    print(f"Error: Could not find '{file_path}'. Make sure the CSV file is placed in your current VS Code working folder!")