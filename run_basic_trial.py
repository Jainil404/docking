import os
import sys
import glob
import shutil
import subprocess
import csv
import itertools
from multiprocessing import Pool, cpu_count

# Automatically ensure RDKit and Meeko are available
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdMolDescriptors
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "rdkit"])
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, Crippen, Lipinski, rdMolDescriptors

from rdkit.Chem import RDConfig

# RDKit's SA_Score helper is located under the contrib directory; import it
# dynamically so static analysis does not flag an unresolved package when the
# module is only available through the RDKit installation path.
sascorer = None
sa_score_dir = os.path.join(RDConfig.RDContribDir, "SA_Score")
if os.path.isdir(sa_score_dir):
    sys.path.insert(0, sa_score_dir)
    try:
        import importlib
        sascorer = importlib.import_module("sascorer")
    except ImportError:
        sascorer = None

HAS_MEEKO = False
try:
    import meeko
    HAS_MEEKO = True
except ImportError:
    print("Installing Meeko for native AutoDock-GPU PDBQT preparation...")
    try:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "meeko"])
        import meeko
        HAS_MEEKO = True
    except Exception:
        print("Meeko installation skipped; using built-in RDKit Gasteiger PDBQT writer.")

# ==============================================================================
# 1. FOLDERS & CONFIGURATION
# ==============================================================================
BASE_DIR = r"C:\M.dock\basic trial"
PDBQT_DIR = os.path.join(BASE_DIR, "01_Ligands_PDBQT")
MAPS_DIR = os.path.join(BASE_DIR, "02_Grid_Maps")
DOCK_DONE_DIR = os.path.join(BASE_DIR, "03_Docking_Done")

SMILES_CSV = os.path.join(BASE_DIR, "basic_trial_smiles_and_admet.csv")
SUMMARY_CSV = os.path.join(BASE_DIR, "basic_trial_docking_summary.csv")

OLD_DOCK_DIR = r"C:\M.dock\dock"
VIGOROUS_DIR = r"C:\M.dock\vigrous run"
VINA_DIR = r"C:\M.dock\vina"

FLD_FILE = os.path.join(MAPS_DIR, "7VSI_basic.maps.fld")
GPF_FILE = os.path.join(MAPS_DIR, "7VSI_basic.gpf")

# High-Resolution Active-Site Grid (70x70x70 @ 0.375 A = 26.25 x 26.25 x 26.25 A)
GRID_NPTS = "70 70 70"
GRID_SPACING = "0.375"
DEFAULT_CENTER = "38.806 44.155 43.821"

NUM_RUNS = "50"
NUM_EVALS = "2500000"
GPU_JOBS = 2  # Simultaneous GPU jobs for RTX 3050

# ==============================================================================
# 2. FUNCTIONAL GROUPS & POSITIONAL TEMPLATE (1,4-Dihydro-4-oxoquinoline-2-carboxamide)
# ==============================================================================
FUNCTIONAL_GROUPS = {
    "Cl": "(Cl)",
    "Br": "(Br)",
    "F": "(F)",
    "CH3": "(C)",
    "OCH3": "(OC)",
    "OH": "(O)",
    "CF3": "(C(F)(F)F)",
    "CN": "(C#N)",
    "NO2": "([N+](=O)[O-])",
    "SO2CH3": "(S(=O)(=O)C)",
    "Ethyl": "(CC)",
    "Isopropyl": "(C(C)C)",
    "NMe2": "(N(C)C)"
}

CORE_POSITIONS = ["R1", "R2", "R3", "R4"]
TAIL_POSITIONS = ["R5", "R6", "R7"]  # R5=ortho, R6=meta, R7=para (eliminates R8/R9 symmetry duplicates)


def build_scaffold_smiles(core_subs=None, tail_subs=None):
    """
    Constructs exact SMILES for the scaffold accepting MULTIPLE substitutions simultaneously.
    Example: core_subs={"R2": "(C)", "R4": "(C)"} generates a di-methyl core.
    """
    slots = {"R1": "", "R2": "", "R3": "", "R4": "", "R5": "", "R6": "", "R7": ""}
    
    # Inject multiple core substituents
    if core_subs:
        for pos, fg_smi in core_subs.items():
            if pos in slots:
                slots[pos] = fg_smi
                
    # Inject multiple tail substituents
    if tail_subs:
        for pos, fg_smi in tail_subs.items():
            if pos in slots:
                slots[pos] = fg_smi

    raw_smi = (
        f"O=C1C=C(C(=O)Nc2c{slots['R5']}c{slots['R6']}c{slots['R7']}cc2)"
        f"Nc2c{slots['R4']}c{slots['R3']}c{slots['R2']}c{slots['R1']}c12"
    )
    mol = Chem.MolFromSmiles(raw_smi)
    if mol is None:
        return None, None
    return Chem.MolToSmiles(mol, isomericSmiles=True), mol


from rdkit.Chem import Descriptors, rdMolDescriptors, Crippen

def compute_swissadme_metrics(mol):
    # Basic Descriptors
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

    # ESOL LogS Calculation (Delaney)
    ap = arom_atoms / heavy_atoms if heavy_atoms > 0 else 0
    esol_logs = 0.16 - (0.63 * logp) - (0.0062 * mw) + (0.066 * rot_bonds) - (0.74 * ap)
    
    # Solubility Class
    if esol_logs > -4.0:
        sol_class = "Soluble"
    elif esol_logs > -6.0:
        sol_class = "Moderate"
    else:
        sol_class = "Poor"

    # Violations
    lipinski_vio = sum([mw > 500, logp > 5, hbd > 5, hba > 10])
    veber_vio = sum([rot_bonds > 10, tpsa > 140])
    
    # Estimate SA Score using RDKit's Contrib folder
    try:
        import sys, os
        from rdkit.Chem import RDConfig
        sys.path.append(os.path.join(RDConfig.RDContribDir, 'SA_Score'))
        import sascorer # type: ignore
        sa_score = round(sascorer.calculateScore(mol), 2)
    except:
        sa_score = 0.0

    return {
        "Formula": rdMolDescriptors.CalcMolFormula(mol),
        "MW": round(mw, 2),
        "Heavy_Atoms": heavy_atoms,
        "Arom_Heavy_Atoms": arom_atoms,
        "Fsp3": round(fsp3, 2),
        "Rotatable_Bonds": rot_bonds,
        "HBD": hbd,
        "HBA": hba,
        "TPSA": round(tpsa, 2),
        "MR": round(mr, 2),
        "Consensus_LogP": round(logp, 2),
        "ESOL_LogS": round(esol_logs, 2),
        "Solubility_Class": sol_class,
        "Lipinski_Violations": lipinski_vio,
        "Veber_Violations": veber_vio,
        "synthetic_accessibility": sa_score
    }


# ==============================================================================
# 3. 3D CONFORMER (ETKDGv3 + MMFF94s) & MEEKO / RDKIT PDBQT GENERATOR
# ==============================================================================
def ad4_atom_type(atom):
    """Assigns exact AutoDock4 atom types for fallback writer."""
    sym = atom.GetSymbol()
    if sym == "C":
        return "A" if atom.GetIsAromatic() else "C"
    if sym == "H":
        nbr = atom.GetNeighbors()[0]
        return "HD" if nbr.GetSymbol() in ("N", "O", "S") else "H"
    if sym == "N":
        if atom.GetTotalNumHs() == 0 and atom.GetFormalCharge() == 0:
            return "NA"
        return "N"
    if sym == "O":
        return "OA"
    if sym == "S":
        return "SA" if atom.GetTotalValence() == 2 else "S"
    if sym in ("F", "Cl", "Br", "I"):
        return sym
    return sym


def write_fallback_pdbqt(mol_3d, out_path):
    """Fallback RDKit Gasteiger-charged PDBQT writer if Meeko encounters an edge case."""
    AllChem.ComputeGasteigerCharges(mol_3d)
    conf = mol_3d.GetConformer()
    rot_bonds = Lipinski.NumRotatableBonds(mol_3d)

    lines = ["REMARK  Generated by RDKit-MMFF94s for AutoDock-GPU", "ROOT"]
    serial = 1
    for atom in mol_3d.GetAtoms():
        atype = ad4_atom_type(atom)
        if atype == "H":
            continue  # Merge non-polar hydrogens
        pos = conf.GetAtomPosition(atom.GetIdx())
        chg = float(atom.GetProp("_GasteigerCharge")) if atom.HasProp("_GasteigerCharge") else 0.0
        if chg != chg or abs(chg) > 5.0:
            chg = 0.0
        name = atom.GetSymbol()[:2]
        lines.append(
            f"ATOM  {serial:5d}  {name:<3s} LIG A   1    "
            f"{pos.x:8.3f}{pos.y:8.3f}{pos.z:8.3f}  1.00  0.00    {chg:6.3f} {atype:<2s}"
        )
        serial += 1
    lines.append("ENDROOT")
    lines.append(f"TORSDOF {rot_bonds}")
    with open(out_path, "w") as f:
        f.write("\n".join(lines) + "\n")


def generate_single_pdbqt(args):
    """Builds 3D MMFF94s geometry from SMILES and writes .pdbqt via Meeko."""
    lig_name, smi, out_pdbqt = args
    if os.path.exists(out_pdbqt) and os.path.getsize(out_pdbqt) > 100:
        return True

    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return False

    mol_3d = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    if AllChem.EmbedMolecule(mol_3d, params) != 0:
        AllChem.EmbedMolecule(mol_3d, useRandomCoords=True)

    try:
        if AllChem.MMFFHasAllMoleculeParams(mol_3d):
            AllChem.MMFFOptimizeMolecule(mol_3d, mmffVariant="MMFF94s", maxIters=500)
        else:
            AllChem.UFFOptimizeMolecule(mol_3d, maxIters=500)
    except Exception:
        pass

    if HAS_MEEKO:
        try:
            from meeko import MoleculePreparation
            preparator = MoleculePreparation()
            mol_setups = preparator.prepare(mol_3d)
            if hasattr(meeko, "PDBQTWriterLegacy"):
                pdbqt_str, is_ok, _ = meeko.PDBQTWriterLegacy.write_string(mol_setups[0])
                if is_ok and pdbqt_str:
                    with open(out_pdbqt, "w") as f:
                        f.write(pdbqt_str)
                    return True
            elif hasattr(preparator, "write_pdbqt_string"):
                pdbqt_str = preparator.write_pdbqt_string()
                if pdbqt_str:
                    with open(out_pdbqt, "w") as f:
                        f.write(pdbqt_str)
                    return True
        except Exception:
            pass

    write_fallback_pdbqt(mol_3d, out_pdbqt)
    return os.path.exists(out_pdbqt)


# ==============================================================================
# 4. GRID MAP & ENVIRONMENT SETUP IN C:\M.dock\basic trial
# ==============================================================================
def setup_grid_and_executables():
    for d in [BASE_DIR, PDBQT_DIR, MAPS_DIR, DOCK_DONE_DIR]:
        os.makedirs(d, exist_ok=True)

    # Copy receptor, AD4 parameters, autogrid4, and AutoDock-GPU exe
    source_folders = [VIGOROUS_DIR, OLD_DOCK_DIR]
    for fname in ["7VSI_C.pdbqt", "AD4_parameters.dat", "AD4.1_bound.dat", "autogrid4.exe"]:
        dst = os.path.join(MAPS_DIR, fname)
        if not os.path.exists(dst):
            for sdir in source_folders:
                src = os.path.join(sdir, fname)
                if os.path.exists(src):
                    shutil.copy2(src, dst)
                    break

    adgpu_exe = None
    for exe_name in ["adgpu.exe", "ad.exe", "AutoDock-GPU.exe"]:
        dst = os.path.join(MAPS_DIR, exe_name)
        if os.path.exists(dst):
            adgpu_exe = dst
            break
        for sdir in source_folders:
            src = os.path.join(sdir, exe_name)
            if os.path.exists(src):
                shutil.copy2(src, dst)
                adgpu_exe = dst
                break
        if adgpu_exe:
            break

    if not adgpu_exe:
        print("ERROR: Could not find AutoDock-GPU executable (ad.exe / adgpu.exe)!")
        sys.exit(1)

    # Build 70x70x70 (0.375 A) maps covering all 13 functional groups + Empagliflozin
    if not os.path.exists(FLD_FILE):
        print("Building 70x70x70 (0.375 A) grid maps inside C:\\M.dock\\basic trial\\02_Grid_Maps ...")
        gpf_text = f"""npts {GRID_NPTS}
gridfld 7VSI_basic.maps.fld
spacing {GRID_SPACING}
receptor_types A C HD N NA OA SA
ligand_types A C Cl F Br HD N NA OA S SA
receptor 7VSI_C.pdbqt
gridcenter {DEFAULT_CENTER}
smooth 0.5
map 7VSI_basic.A.map
map 7VSI_basic.C.map
map 7VSI_basic.Cl.map
map 7VSI_basic.F.map
map 7VSI_basic.Br.map
map 7VSI_basic.HD.map
map 7VSI_basic.N.map
map 7VSI_basic.NA.map
map 7VSI_basic.OA.map
map 7VSI_basic.S.map
map 7VSI_basic.SA.map
elecmap 7VSI_basic.e.map
dsolvmap 7VSI_basic.d.map
dielectric -0.1465
"""
        with open(GPF_FILE, "w") as gf:
            gf.write(gpf_text)

        ag_exe = os.path.join(MAPS_DIR, "autogrid4.exe")
        if not os.path.exists(ag_exe):
            ag_exe = "autogrid4"
        subprocess.run([ag_exe, "-p", "7VSI_basic.gpf", "-l", "7VSI_basic.glg"], cwd=MAPS_DIR, check=True)
        print("Grid maps generated!\n")

    return adgpu_exe


# ==============================================================================
# 5. AUTODOCK-GPU EXECUTION & DLG PARSER
# ==============================================================================
def parse_dlg(dlg_path, mol_dir, ligand_name):
    if not os.path.exists(dlg_path):
        return None, None, 0

    runs_data = {}
    current_run = None
    current_energy = None
    capture = False
    lines = []

    with open(dlg_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("DOCKED: MODEL"):
                capture = True
                lines = []
                try:
                    current_run = int(line.split("MODEL")[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass
            if "Run = " in line:
                try:
                    current_run = int(line.split("Run = ")[1].split()[0])
                except (IndexError, ValueError):
                    pass
            if capture:
                lines.append(line)
            if "Estimated Free Energy of Binding" in line and "=" in line:
                try:
                    current_energy = float(line.split("=")[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass
            if line.startswith("DOCKED: ENDMDL"):
                capture = False
                if current_run is not None and current_energy is not None:
                    runs_data[current_run] = {"energy": current_energy, "lines": lines}
                current_energy = None
                lines = []

    if not runs_data:
        return None, None, 0

    neg_runs = {r: d["energy"] for r, d in runs_data.items() if d["energy"] < 0.0}
    best_run = min(runs_data.keys(), key=lambda r: runs_data[r]["energy"])
    best_energy = runs_data[best_run]["energy"]

    scores_txt = os.path.join(mol_dir, f"{ligand_name}_negative_scores.txt")
    with open(scores_txt, "w") as sf:
        sf.write(f"Ligand: {ligand_name}\n")
        sf.write(f"Best Binding Energy: {best_energy:.2f} kcal/mol (Run {best_run})\n")
        sf.write(f"Negative Affinity Runs: {len(neg_runs)} / {len(runs_data)}\n")
        sf.write("=" * 45 + "\n")
        for r_num, data in sorted(runs_data.items(), key=lambda x: x[1]["energy"]):
            if data["energy"] < 0.0:
                sf.write(f"Run {r_num:<10} {data['energy']:>8.2f} kcal/mol\n")

    best_pose = os.path.join(mol_dir, f"run_{best_run}_best_pose.pdbqt")
    with open(best_pose, "w") as pf:
        for raw in runs_data[best_run]["lines"]:
            clean = raw[8:] if raw.startswith("DOCKED: ") else (raw[7:] if raw.startswith("DOCKED:") else raw)
            if not clean.startswith(("USER", "MODEL", "ENDMDL")):
                pf.write(clean)

    return best_energy, best_run, len(neg_runs)


def dock_single_ligand(args):
    ligand_pdbqt, adgpu_exe, meta = args
    ligand_name = meta["Ligand_Name"]

    mol_dir = os.path.join(DOCK_DONE_DIR, ligand_name)
    os.makedirs(mol_dir, exist_ok=True)

    resnam = os.path.join(mol_dir, ligand_name)
    dlg_path = f"{resnam}.dlg"

    if os.path.exists(dlg_path):
        best_e, best_r, neg_c = parse_dlg(dlg_path, mol_dir, ligand_name)
        if best_e is not None:
            print(f"[{ligand_name}] Skipped (Done) -> {best_e:.2f} kcal/mol")
            return {**meta, "Best_Energy_kcal_mol": best_e, "Best_Run": best_r, "Neg_Runs": neg_c}

    cmd = [
        adgpu_exe,
        "--ffile", FLD_FILE,
        "--lfile", ligand_pdbqt,
        "--nrun", NUM_RUNS,
        "--nev", NUM_EVALS,
        "--resnam", resnam
    ]
    subprocess.run(cmd, cwd=MAPS_DIR, capture_output=True, text=True)
    best_e, best_r, neg_c = parse_dlg(dlg_path, mol_dir, ligand_name)

    if best_e is not None:
        print(f"[{ligand_name}] Docked -> Best Energy: {best_e:.2f} kcal/mol (Run {best_r})")
        return {**meta, "Best_Energy_kcal_mol": best_e, "Best_Run": best_r, "Neg_Runs": neg_c}
    else:
        print(f"[{ligand_name}] FAILED")
        return {**meta, "Best_Energy_kcal_mol": "FAILED", "Best_Run": "N/A", "Neg_Runs": 0}


def write_master_docking_csv(all_rows):
    """Writes the ranked summary CSV with custom sorting and combined amine columns."""
    if not all_rows:
        return

    # 1. Combine Core and Tail Starting Materials into a single column
    for row in all_rows:
        core_amine = row.get("Core_Starting_Material", "N/A")
        tail_amine = row.get("Tail_Starting_Material", "N/A")
        # Formats exactly as requested: Core + Tail
        row["Amines (core + tail)"] = f"{core_amine} + {tail_amine}"

    # 2. Custom Sorting Logic
    def get_sort_key(row):
        # Default energy to 999.0 if failed so it drops to the very bottom
        try:
            energy = float(row.get("Best_Energy_kcal_mol", 999.0))
        except (ValueError, TypeError):
            energy = 999.0
            
        core_pos = str(row.get("Core_Position", ""))
        core_grp = str(row.get("Core_Group", ""))
        tail_pos = str(row.get("Tail_Position", ""))
        tail_grp = str(row.get("Tail_Group", ""))
        
        # Priority 1: p-Toluidine (CH3 at Core R2 or Tail R7)
        # We use 'in' so it also catches the multi-substituted di-CH3 groups we added earlier
        has_p_tol = ("R2" in core_pos and "CH3" in core_grp) or ("R7" in tail_pos and "CH3" in tail_grp)
        
        # Priority 2: 4-Fluoroaniline (F at Core R2 or Tail R7)
        has_4_f = ("R2" in core_pos and "F" in core_grp) or ("R7" in tail_pos and "F" in tail_grp)
        
        # Priority 3: 4-methylsulfonylaniline (SO2CH3 at Core R2 or Tail R7)
        has_so2ch3 = ("R2" in core_pos and "SO2CH3" in core_grp) or ("R7" in tail_pos and "SO2CH3" in tail_grp)
        
        if has_p_tol:
            priority = 1
        elif has_4_f:
            priority = 2
        elif has_so2ch3:
            priority = 3
        else:
            priority = 4
            
        # Returns a tuple. Python will sort by Priority first (1, 2, 3, 4). 
        # If two molecules have the same priority, it sorts by energy (lowest/most negative first).
        return (priority, energy)

    sorted_rows = sorted(all_rows, key=get_sort_key)

    # 3. Rearrange Column Order (Moving combined amines, Log P, and SA score to the front)
    priority_cols = [
        "Ligand_Name", 
        "Best_Energy_kcal_mol", 
        "Amines (core + tail)", 
        "Consensus_LogP", 
        "synthetic_accessibility", 
        "Best_Run", 
        "Neg_Runs",
        "Core_Position", "Core_Group", "Tail_Position", "Tail_Group"
    ]

    # Collect all remaining ADMET metrics dynamically
    dynamic_cols = []
    for row in sorted_rows:
        for k in row.keys():
            if k not in priority_cols and k not in dynamic_cols and k != "SMILES":
                # Do not re-add the old individual starting material columns
                if k not in ["Core_Starting_Material", "Tail_Starting_Material"]:
                    dynamic_cols.append(k)

    # Build final fieldnames list and append SMILES to the very end
    fieldnames = [c for c in priority_cols if any(c in r for r in sorted_rows)] + dynamic_cols + ["SMILES"]

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted_rows)
    def get_energy(row):
        try:
            return float(row.get("Best_Energy_kcal_mol", 999.0))
        except (ValueError, TypeError):
            return 999.0
            
    sorted_rows = sorted(all_rows, key=get_energy)

    # Preferred leading order for standard docking identifiers
    priority_cols = [
        "Ligand_Name", "Best_Energy_kcal_mol", "Best_Run", "Neg_Runs",
        "Core_Position", "Core_Group", "Tail_Position", "Tail_Group",
        "Core_Starting_Material", "Tail_Starting_Material"
    ]

    # Collect all existing keys dynamically across all records
    dynamic_cols = []
    for row in sorted_rows:
        for k in row.keys():
            if k not in priority_cols and k not in dynamic_cols and k != "SMILES":
                dynamic_cols.append(k)

    # Place priority columns first, all ADMET/physicochemical metrics in middle, SMILES last
    fieldnames = [c for c in priority_cols if any(c in r for r in sorted_rows)] + dynamic_cols + ["SMILES"]

    with open(SUMMARY_CSV, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sorted_rows)

def get_starting_material_name(pos, group_name):
    """Predicts the commercial aniline starting material required for synthesis."""
    if group_name == "H" or pos == "H" or group_name == "Control": 
        return "Aniline"
    
    # Map diagram positions to standard aniline numbering
    pos_map = {"R1": "3", "R2": "4", "R3": "3", "R4": "2", "R5": "2", "R6": "3", "R7": "4"}
    num = pos_map.get(pos, "")
    
    # Map your abbreviations to chemical prefixes
    g_map = {
        "Cl": "chloro", "Br": "bromo", "F": "fluoro", "CH3": "methyl",
        "OCH3": "methoxy", "OH": "hydroxy", "CF3": "trifluoromethyl",
        "CN": "cyano", "NO2": "nitro", "SO2CH3": "methylsulfonyl",
        "Ethyl": "ethyl", "Isopropyl": "isopropyl", "NMe2": "dimethylamino"
    }
    prefix = g_map.get(group_name, group_name)
    return f"{num}-{prefix}aniline"

if __name__ == "__main__":
    adgpu_exe = setup_grid_and_executables()

    
    print("Generating 2,028 mono-substituted R1-R4 (Core) x R5-R7 (Tail) SMILES + Parent baseline...")
    library_records = []
    parent_smi, parent_mol = build_scaffold_smiles()

    if parent_mol:
        library_records.append({
            "Ligand_Name": "Core_H__Tail_H_Parent",
            "Core_Position": "H",
            "Core_Group": "H",
            "Tail_Position": "H",
            "Tail_Group": "H",
            "Core_Starting_Material": get_starting_material_name("H", "H"),
            "Tail_Starting_Material": get_starting_material_name("H", "H"),
            "SMILES": parent_smi,
            **compute_swissadme_metrics(parent_mol)
        })
        # ---> ADD CONTROL 2 <---
    control2_smi = "C1C(Cl)=CC2N(CC3N(CCC)C(CCC4C=CC(Cl)=CC=4)=NN=3)C(=O)COC=2C=1Cl"
    from rdkit import Chem
    control2_mol = Chem.MolFromSmiles(control2_smi)
    
    if control2_mol:
        library_records.append({
            "Ligand_Name": "Control_2",
            "Core_Position": "Control",
            "Core_Group": "Control",
            "Tail_Position": "Control",
            "Tail_Group": "Control",
            "Core_Starting_Material": "N/A",
            "Tail_Starting_Material": "N/A",
            "SMILES": control2_smi,
            **compute_swissadme_metrics(control2_mol)
        })
    # -----------------------
    # Generate all 4 x 13 x 3 x 13 = 2,028 cross-combinations
    for c_pos in CORE_POSITIONS:
        for c_name, c_smi in FUNCTIONAL_GROUPS.items():
            for t_pos in TAIL_POSITIONS:
                for t_name, t_smi in FUNCTIONAL_GROUPS.items():
                    lig_name = f"Core_{c_pos}_{c_name}__Tail_{t_pos}_{t_name}"
                    can_smi, mol = build_scaffold_smiles(core_subs={c_pos: c_smi}, tail_subs={t_pos: t_smi})
                    if mol:
                        admet = compute_swissadme_metrics(mol)
                        library_records.append({
                            "Ligand_Name": lig_name,
                            "Core_Position": c_pos,
                            "Core_Group": c_name,
                            "Tail_Position": t_pos,
                            "Tail_Group": t_name,
                            "Core_Starting_Material": get_starting_material_name(c_pos, c_name),
                            "Tail_Starting_Material": get_starting_material_name(t_pos, t_name),
                            "SMILES": can_smi,
                            **admet
                        })

    # Save master SMILES & ADMET table openly in C:\M.dock\basic trial
    with open(SMILES_CSV, "w", newline="", encoding="utf-8") as sf:
        writer = csv.DictWriter(sf, fieldnames=library_records[0].keys())
        writer.writeheader()
        writer.writerows(library_records)

    print(f"Saved {len(library_records)} SMILES + ADMET profiles to: {SMILES_CSV}\n")

    
    print(f"Building 3D MMFF94s conformers & .pdbqt files in {PDBQT_DIR} ...")
    prep_tasks = [
        (rec["Ligand_Name"], rec["SMILES"], os.path.join(PDBQT_DIR, f"{rec['Ligand_Name']}.pdbqt"))
        for rec in library_records
    ]

    workers = max(2, min(cpu_count() - 1, 8))
    with Pool(processes=workers) as pool:
        pool.map(generate_single_pdbqt, prep_tasks)

    print("All 3D .pdbqt ligand files ready!\n")

    dock_queue = []
    empa_dst = os.path.join(PDBQT_DIR, "empa.pdbqt") 
    dock_queue.append((
            empa_dst,
            adgpu_exe,
            {
                "Ligand_Name": "empa_control",
                "Core_Position": "Control", "Core_Group": "Control",
                "Tail_Position": "Control", "Tail_Group": "Control",
                "Core_Starting_Material": "N/A",
                "Tail_Starting_Material": "N/A",
                "SMILES": "Control_Empagliflozin",
                "MW": 450.91, "Consensus_LogP": 1.8, "ESOL_LogS": -3.8,
                "Solubility_Class": "Soluble", "Fsp3": 0.43,
                "HBD": 4, "HBA": 7, "TPSA": 109.1, "MR": 114.0,
                "Lipinski_Violations": 0, "Veber_Violations": 0,
                "synthetic_accessibility": 0.0
            }
        ))

    for rec in library_records:
        pdbqt_file = os.path.join(PDBQT_DIR, f"{rec['Ligand_Name']}.pdbqt")
        if os.path.exists(pdbqt_file):
            dock_queue.append((pdbqt_file, adgpu_exe, rec))

    # 4. Run AutoDock-GPU (70x70x70 @ 0.375 A) with live CSV saving & auto-resume
    print(f"Starting AutoDock-GPU screening for {len(dock_queue)} molecules...")
    completed_results = []

    with Pool(processes=GPU_JOBS) as pool:
        for idx, res in enumerate(pool.imap_unordered(dock_single_ligand, dock_queue), start=1):
            completed_results.append(res)
            if idx % 10 == 0 or idx == len(dock_queue):
                write_master_docking_csv(completed_results)

    write_master_docking_csv(completed_results)
    print("\n" + "=" * 70)
    print("BASIC TRIAL GENERATION & DOCKING COMPLETE!")
    print(f"1. SMILES & ADMET CSV : {SMILES_CSV}")
    print(f"2. Ranked Docking CSV : {SUMMARY_CSV}")
    print("=" * 70)