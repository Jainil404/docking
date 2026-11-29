import pandas as pd
import os

# 1. Standardized IUPAC List of Available Chemicals (Notes + Explicit Request)
in_stock = [
    "aniline",                  # Standard Unsubstituted Base
    "2-hydroxyaniline",         # o-Hydroxy aniline
    "4-hydroxyaniline",         # p-Hydroxy aniline / 4-amino phenol
    "4-fluoroaniline",          # 4-Fluoro aniline
    "4-bromoaniline",           # p-Bromo aniline / 4-bromoaniline
    "4-methylsulfonylaniline",  # 4-(Methyl Sulfonyl) aniline
    "3-nitroaniline",           # m-nitro aniline
    "2-nitroaniline",           # o-nitro aniline
    "4-isopropylaniline",       # 4-iso propyl aniline
    "diphenylamine",            # diphenyl amine
    # Additional compounds extracted from handwritten inventory records:
    "3,4-dimethoxyaniline",
    "4-phenoxyaniline",
    "3,4-difluoroaniline",
    "4-(trifluoromethoxy)aniline",
    "4-(morpholin-4-yl)aniline",
    "4-(1,2,4-triazol-1-yl)aniline",
    "4-(4-fluorobenzyl)aniline",
    "4-(thiophen-2-ylmethyl)aniline",
    "4-(4-ethoxyphenoxy)aniline",
    "4-(1h-pyrrol-1-yl)aniline"
]

csv_path = r"C:\M.dock\basic trial\basic_trial_docking_summary.csv"
out_path = r"C:\M.dock\basic trial\wet_lab_synthesis_targets.csv"

# Load master docking summary
df = pd.read_csv(csv_path)

# 2. Inventory Matching Function
def check_inventory(chemical_name):
    if pd.isna(chemical_name):
        return "No"
    # Clean and convert to lowercase for exact matching
    return "Yes" if str(chemical_name).lower().strip() in in_stock else "No"

df['Core_In_Stock'] = df['Core_Starting_Material'].apply(check_inventory)
df['Tail_In_Stock'] = df['Tail_Starting_Material'].apply(check_inventory)

# 3. Determine Synthesis Readiness
def get_readiness(row):
    if row['Core_In_Stock'] == "Yes" and row['Tail_In_Stock'] == "Yes":
        return "READY (Both Available)"
    elif row['Core_In_Stock'] == "Yes":
        return "Core Only Available"
    elif row['Tail_In_Stock'] == "Yes":
        return "Tail Only Available"
    else:
        return "Order Needed"

df['Inventory_Match'] = df.apply(get_readiness, axis=1)

# 4. Filter and Sort for the Wet Lab
# Convert binding energy to float for accurate sorting
df['Best_Energy_kcal_mol'] = pd.to_numeric(df['Best_Energy_kcal_mol'], errors='coerce')

# Custom sorting weight: Prioritize "READY" items, then by Best Docking Score
stock_weights = {
    "READY (Both Available)": 1,
    "Core Only Available": 2,
    "Tail Only Available": 2,
    "Order Needed": 3
}
df['Sort_Weight'] = df['Inventory_Match'].map(stock_weights)

# Apply wet-lab feasibility filter: SA Score < 3.5 means it is physically easy to synthesize
df_filtered = df[df['synthetic_accessibility'] < 3.5].copy()

# Sort the final table
df_sorted = df_filtered.sort_values(by=['Sort_Weight', 'Best_Energy_kcal_mol'], ascending=[True, True])
df_sorted = df_sorted.drop(columns=['Sort_Weight'])

# Export
df_sorted.to_csv(out_path, index=False)
print(f"Wet-lab filtering complete! Saved {len(df_sorted)} viable targets to:")
print(out_path)