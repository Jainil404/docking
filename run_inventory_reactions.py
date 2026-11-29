import os
import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors, Crippen, PandasTools

# 1. Separated Wet-Lab Inventories
INVENTORY_BASE = [
    {"Name": "Aniline (Plain)", "SMILES": "Nc1ccccc1"},
    {"Name": "m-Nitro aniline", "SMILES": "Nc1cccc([N+](=O)[O-])c1"},
    {"Name": "2,4-Dinitro aniline", "SMILES": "Nc1ccc([N+](=O)[O-])cc1[N+](=O)[O-]"},
    {"Name": "m-Chloro aniline", "SMILES": "Nc1cccc(Cl)c1"},
    {"Name": "2-Trifluoromethyl aniline", "SMILES": "Nc1ccccc1C(F)(F)F"},
    {"Name": "2-Isopropyl aniline", "SMILES": "Nc1ccccc1C(C)C"},
    {"Name": "o-Amino phenol", "SMILES": "Nc1ccccc1O"},
    {"Name": "m-Amino phenol (3-Aminophenol)", "SMILES": "Nc1cccc(O)c1"},
    {"Name": "p-Amino phenol", "SMILES": "Nc1ccc(O)cc1"},
    {"Name": "4-Fluoro aniline", "SMILES": "Nc1ccc(F)cc1"},
    {"Name": "5-Amino salicylic acid", "SMILES": "Nc1ccc(O)c(C(=O)O)c1"},
    {"Name": "3-Amino-4-methyl benzoic acid", "SMILES": "Cc1ccc(C(=O)O)cc1N"},
    {"Name": "2-Amino acetophenone", "SMILES": "CC(=O)c1ccccc1N"},
    {"Name": "2-Ethyl aniline", "SMILES": "CCc1ccccc1N"},
    {"Name": "p-Bromo aniline", "SMILES": "Nc1ccc(Br)cc1"},
    {"Name": "o-Phenylene diamine", "SMILES": "Nc1ccccc1N"}
]

INVENTORY_HETERO = [
    {"Name": "3-Amino pyridine", "SMILES": "Nc1cccnc1"},
    {"Name": "2-Amino pyridine", "SMILES": "Nc1ccccn1"},
    {"Name": "2-Amino-6-methyl pyridine", "SMILES": "Cc1cccc(N)n1"},
    {"Name": "2-Amino-5-bromo pyridine", "SMILES": "Nc1ccc(Br)cn1"},
    {"Name": "2-Amino thiazole", "SMILES": "Nc1sccn1"},
    {"Name": "p-Amino Antipyrine", "SMILES": "Cc1c(N)c(=O)n(c2ccccc2)n1C"}
]

# 2. ADMET & Polarity Calculator
def compute_admet(mol):
    mw = Descriptors.MolWt(mol)
    logp = Crippen.MolLogP(mol)
    hbd = rdMolDescriptors.CalcNumLipinskiHBD(mol)
    hba = rdMolDescriptors.CalcNumLipinskiHBA(mol)
    tpsa = rdMolDescriptors.CalcTPSA(mol)
    mr = Crippen.MolMR(mol)
    rot_bonds = rdMolDescriptors.CalcNumRotatableBonds(mol)
    fsp3 = rdMolDescriptors.CalcFractionCSP3(mol)
    heavy_atoms = mol.GetNumHeavyAtoms()
    arom_atoms = sum(1 for atom in mol.GetAtoms() if atom.GetIsAromatic())

    # Polarity Classification based on TPSA
    if tpsa < 40: polarity = "Low (Lipophilic)"
    elif tpsa <= 90: polarity = "Moderate"
    elif tpsa <= 140: polarity = "High (Polar)"
    else: polarity = "Very High (Highly Polar)"

    ap = arom_atoms / heavy_atoms if heavy_atoms > 0 else 0
    esol_logs = 0.16 - (0.63 * logp) - (0.0062 * mw) + (0.066 * rot_bonds) - (0.74 * ap)
    
    if esol_logs > -4.0: sol_class = "Soluble"
    elif esol_logs > -6.0: sol_class = "Moderate"
    else: sol_class = "Poor"

    lipinski_vio = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    veber_vio = sum([rot_bonds > 10, tpsa > 140])
    
    try:
        import sys
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
        import sascorer # type: ignore
        sa_score = round(sascorer.calculateScore(mol), 2)
    except:
        sa_score = 0.0

    return {
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "MW": round(mw, 2), 
        "Log_P": round(logp, 2),
        "Polarity_Class": polarity,
        "TPSA_Score": round(tpsa, 2),
        "Heavy_Atoms": heavy_atoms, 
        "Arom_Heavy_Atoms": arom_atoms,
        "Fraction_Csp3": round(fsp3, 2), 
        "Rotatable_Bonds": rot_bonds,
        "HBD": hbd, 
        "HBA": hba, 
        "MR": round(mr, 2),
        "ESOL_LogS": round(esol_logs, 2),
        "Solubility_Class": sol_class, 
        "Lipinski_Violations": lipinski_vio,
        "Veber_Violations": veber_vio, 
        "Synthetic_Accessibility": sa_score
    }

# 3. SMARTS Reaction Definitions
rxn1 = AllChem.ReactionFromSmarts('[c:1]-[NX3;H1,H2:2].[O:3]=[C:4]([O:9])-[C:5]#[C:6]-[C:7]([O:10])=[O:8] >> [c:1]-[NX3:2]-[C:5](-[C:4](=[O:3])[O:9])=[C:6]-[C:7](=[O:8])[O:10]')
dead_mol = Chem.MolFromSmiles('CCOC(=O)C#CC(=O)OCC')

rxn2 = AllChem.ReactionFromSmarts('[cH:1][c:2][NX3;H2:3] >> CCOC(=O)C4=CC(=O)[c:1][c:2][N:3]4')
c5_unhindered_pattern = Chem.MolFromSmarts('O=c1cc(C(=O)OCC)[nH]c2c1[cH]a~a~a2')

# 4. Processing Function
def process_inventory(inventory_list, p1_list, p2_list):
    for item in inventory_list:
        aniline_name = item["Name"]
        mol = Chem.MolFromSmiles(item["SMILES"])
        
        # --- Generate Product 1 ---
        p1_reactions = rxn1.RunReactants((mol, dead_mol))
        if p1_reactions:
            p1_mol = p1_reactions[0][0]
            Chem.SanitizeMol(p1_mol)
            row_data = {"Starting_Aniline": aniline_name, "Generated_SMILES": Chem.MolToSmiles(p1_mol)}
            row_data.update(compute_admet(p1_mol))
            p1_list.append(row_data)

        # --- Generate Product 2 ---
        p2_reactions = rxn2.RunReactants((mol,))
        if p2_reactions:
            uniq_prods = set()
            for p in p2_reactions:
                try:
                    Chem.SanitizeMol(p[0])
                    uniq_prods.add(Chem.MolToSmiles(p[0]))
                except: pass
                
            uniq_prods = list(uniq_prods)
            best_p2_smi = None
            
            for smi in uniq_prods:
                if Chem.MolFromSmiles(smi).HasSubstructMatch(c5_unhindered_pattern):
                    best_p2_smi = smi
                    break
            
            if not best_p2_smi and uniq_prods:
                best_p2_smi = uniq_prods[0] 

            p2_mol = Chem.MolFromSmiles(best_p2_smi)
            row_data = {"Starting_Aniline": aniline_name, "Generated_SMILES": best_p2_smi}
            row_data.update(compute_admet(p2_mol))
            p2_list.append(row_data)
        else:
            p2_list.append({"Starting_Aniline": aniline_name, "Notes": "Failed: No valid cyclization site", "Generated_SMILES": None})

product1_results = []
product2_results = []

process_inventory(INVENTORY_BASE, product1_results, product2_results)

# Inject blank rows for separation
for _ in range(4):
    product1_results.append({"Starting_Aniline": ""})
    product2_results.append({"Starting_Aniline": ""})

process_inventory(INVENTORY_HETERO, product1_results, product2_results)

# 5. Export to Excel with 2D Structures Embedded
folder_path = r"C:\M.dock\available anilines"
os.makedirs(folder_path, exist_ok=True)


def save_excel_with_images(data_list, filename):
    df = pd.DataFrame(data_list)
    
    # Safely generate molecule objects, skipping empty rows or "Failed" strings
    def safe_convert(smi):
        if pd.isna(smi) or not isinstance(smi, str) or smi == "" or "Failed" in smi:
            return None
        return Chem.MolFromSmiles(smi)
        
    # Apply the safe converter to create the Structure column
    df['Structure'] = df.get('Generated_SMILES', pd.Series(dtype=str)).apply(safe_convert)
    
    # Delete the text-based SMILES column so only the image remains
    if 'Generated_SMILES' in df.columns:
        df = df.drop(columns=['Generated_SMILES'])
        
    # Reorder columns to put the image right next to the Aniline name
    cols = df.columns.tolist()
    if 'Structure' in cols:
        cols.insert(1, cols.pop(cols.index('Structure')))
        df = df[cols]

    # FIX: xlsxwriter crashes on NaN (Not a Number) values. 
    # We replace all NaN values with empty strings, except in the Structure image column.
    for col in df.columns:
        if col != 'Structure':
            df[col] = df[col].fillna("")

    # Save to Excel
    out_path = os.path.join(folder_path, filename)
    PandasTools.SaveXlsxFromFrame(df, out_path, molCol='Structure', size=(175, 175))
    print(f"Successfully saved {filename} with 2D structures embedded.")
save_excel_with_images(product1_results, "product1_diethyl_anilinomaleates.xlsx")
save_excel_with_images(product2_results, "product2_quinolones.xlsx")