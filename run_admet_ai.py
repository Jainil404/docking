import pandas as pd
from admet_ai import ADMETModel

# 1. File Paths
input_csv = r"C:\M.dock\basic trial\wet_lab_synthesis_targets.csv"
output_csv = r"C:\M.dock\basic trial\final_wet_lab_with_toxicity.csv"

print("Loading data...")
df = pd.read_csv(input_csv)

# To save time, let's only run the heavy AI models on the compounds you can actually synthesize
# (Filtering out 'Order Needed' if you only want immediate targets, or just run them all)
targets_df = df[df['Inventory_Match'].isin(["READY (Both Available)", "Core Only Available", "Tail Only Available"])].copy()
smiles_list = targets_df['SMILES'].tolist()

print(f"Initializing ADMET-AI deep learning model for {len(smiles_list)} compounds...")
print("(This may take a minute to load the ML weights into memory)")
model = ADMETModel()

# 2. Run the AI Predictions
print("Predicting toxicity and pharmacokinetic profiles...")
# Predict takes a list of SMILES strings and returns a pandas DataFrame of all ADMET properties
admet_predictions = model.predict(smiles=smiles_list)

# 3. Keep ALL ADMET-AI Predictions (Pharmacokinetics, CYPs, BBB, GI, etc.)
# Instead of filtering for just 4 columns, we will merge the entire output
admet_filtered = admet_predictions.copy()

# 4. Merge results side-by-side with your docking/inventory data
targets_df = targets_df.reset_index(drop=True)
admet_filtered = admet_filtered.reset_index(drop=True)

# This will attach all 80+ pharmacokinetic and toxicity parameters to your CSV
final_df = pd.concat([targets_df, admet_filtered], axis=1)

final_df = pd.concat([targets_df, admet_filtered], axis=1)

# 5. Save the final dataset
final_df.to_csv(output_csv, index=False)
print("==================================================")
print("SUCCESS! Final toxicity screening complete.")
print(f"Saved to: {output_csv}")
print("==================================================")