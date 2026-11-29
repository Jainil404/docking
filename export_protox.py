import pandas as pd
import os

# FIXED PATH: Added the "basic trial" subfolder so Python can find the CSV
csv_path = r"C:\M.dock\basic trial\basic_trial_docking_summary.csv"
out_path = r"C:\M.dock\protox_batch_upload.txt"

# Load your master summary
df = pd.read_csv(csv_path)

# Convert binding energies to numbers so we can sort them properly
df['Best_Energy_kcal_mol'] = pd.to_numeric(df['Best_Energy_kcal_mol'], errors='coerce')

# Filter for the best molecules: Good docking score, 0 Lipinski violations, Easy to synthesize (SA < 3.5)
best_hits = df[
    (df['Best_Energy_kcal_mol'] < -9.0) & 
    (df['Lipinski_Violations'] == 0) & 
    (df['synthetic_accessibility'] < 3.5)
].copy()

# Sort by best (most negative) binding energy and take the top 50
best_hits = best_hits.sort_values(by='Best_Energy_kcal_mol', ascending=True).head(50)

# ProTox requires a file with exactly two columns separated by a space/tab: [SMILES] [Name]
best_hits[['SMILES', 'Ligand_Name']].to_csv(out_path, sep='\t', index=False, header=False)

print(f"Exported top {len(best_hits)} hits to {out_path}")
print("Go to the ProTox 3.0 website, select 'Batch Prediction', and upload this text file.")