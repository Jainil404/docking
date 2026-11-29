import pandas as pd
import os

# --- PATHS TO YOUR CSV FILES ---
# Update these paths if your files are saved in a different folder!
SMILES_CSV = r"C:\M.dock\basic trial\basic_trial_smiles_and_admet.csv"
DOCKING_CSV = r"C:\M.dock\basic trial\basic_trial_docking_summary.csv"
WET_LAB_CSV = r"C:\M.dock\basic trial\final_wet_lab_with_toxicity.csv"
def format_thesis_csv(file_path):
    if not os.path.exists(file_path):
        print(f"File not found: {file_path}")
        return

    # Read the original CSV
    df = pd.read_csv(file_path)

    # 1. Rename existing columns to perfectly match the image
    rename_map = {
        "Ligand_Name": "Compound",
        "Best_Energy_kcal_mol": "Energy",
        "Consensus_LogP": "Log P",
        "synthetic_accessibility": "SA"
    }
    df.rename(columns=rename_map, inplace=True)

    # 2. Add missing columns (e.g., Energy for the pre-docking SMILES file)
    if "Energy" not in df.columns:
        df["Energy"] = "Pending"

    # 3. Create the combined "Amines (core + tail)" column
    if "Core_Starting_Material" in df.columns and "Tail_Starting_Material" in df.columns:
        df["Amines (core + tail)"] = df["Core_Starting_Material"].astype(str) + " + " + df["Tail_Starting_Material"].astype(str)
    elif "Amines (core + tail)" not in df.columns:
        df["Amines (core + tail)"] = "N/A"

    # 4. Create the combined "Lip / Veber" violations column
    if "Lipinski_Violations" in df.columns and "Veber_Violations" in df.columns:
        df["Lip / Veber"] = df["Lipinski_Violations"].astype(str) + " / " + df["Veber_Violations"].astype(str)
    elif "Lip / Veber" not in df.columns:
        df["Lip / Veber"] = "N/A"

    # 5. Add the '#' (Index/Row Number) column to the very beginning
    if '#' in df.columns:
        df.drop(columns=['#'], inplace=True)
    df.insert(0, '#', range(1, len(df) + 1))

    # 6. Define the strict target order from the image
    target_cols = [
        '#', 
        'Compound', 
        'Energy', 
        'Amines (core + tail)', 
        'Log P', 
        'TPSA', 
        'SA', 
        'Lip / Veber'
    ]

    # 7. Collect all other underlying data columns (so we don't delete your hard work!)
    other_cols = [col for col in df.columns if col not in target_cols]

    # 8. Rearrange the DataFrame: Target columns FIRST, then everything else
    df = df[target_cols + other_cols]

    # Save over the original file
    df.to_csv(file_path, index=False)
    print(f"Successfully formatted! {os.path.basename(file_path)} now matches the thesis table.")

# Execute formatting on both files
format_thesis_csv(SMILES_CSV)
format_thesis_csv(DOCKING_CSV)
format_thesis_csv(WET_LAB_CSV)