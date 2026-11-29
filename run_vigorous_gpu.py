import os
import glob
import shutil
import subprocess
import csv
from multiprocessing import Pool

# ==============================================================================
# FOLDERS & PATHS
# ==============================================================================
VIGOROUS_DIR = r"C:\M.dock\vigrous run"
OLD_DOCK_DIR = r"C:\M.dock\dock"
VINA_DIR = r"C:\M.dock\vina"
CONTROL_DIR = r"C:\M.dock\control"

LIGANDS_SRC_A = r"C:\M.dock\all\ligands_pdbqt\ligands_pdbqt"
LIGANDS_SRC_B = os.path.join(LIGANDS_SRC_A, "Docking_Done")

GPF_FILE = os.path.join(VIGOROUS_DIR, "7VSI_vigorous.gpf")
GLG_FILE = os.path.join(VIGOROUS_DIR, "7VSI_vigorous.glg")
FLD_FILE = os.path.join(VIGOROUS_DIR, "7VSI_vigorous.maps.fld")
CL_MAP_FILE = os.path.join(VIGOROUS_DIR, "7VSI_vigorous.Cl.map")
SUMMARY_CSV = os.path.join(VIGOROUS_DIR, "vigorous_gpu_summary.csv")

# High-Resolution Expanded Active-Site Grid Parameters (26.25 x 26.25 x 26.25 A)
GRID_NPTS = "70 70 70"
GRID_SPACING = "0.375"
DEFAULT_CENTER = "38.806 44.155 43.821"

# GPU Simulation Parameters
NUM_RUNS = "50"
NUM_EVALS = "2500000"
CORES_TO_USE = 2


def get_active_site_center():
    """Reads gridcenter from C:\\M.dock\\dock\\grid.gpf or 7VSI_C.gpf if available."""
    for gpf_name in ["7VSI_C.gpf", "grid.gpf"]:
        gpf_path = os.path.join(OLD_DOCK_DIR, gpf_name)
        if os.path.exists(gpf_path):
            with open(gpf_path, "r", errors="ignore") as f:
                for line in f:
                    if line.strip().startswith("gridcenter"):
                        parts = line.strip().split()
                        if len(parts) >= 4 and parts[1].lower() != "auto":
                            return f"{parts[1]} {parts[2]} {parts[3]}"
    return DEFAULT_CENTER


def setup_vigorous_environment():
    """Ensures 70x70x70 maps (including Cl for Empagliflozin) exist in C:\\M.dock\\vigrous run."""
    os.makedirs(VIGOROUS_DIR, exist_ok=True)

    for filename in ["7VSI_C.pdbqt", "AD4_parameters.dat", "AD4.1_bound.dat", "autogrid4.exe"]:
        src = os.path.join(OLD_DOCK_DIR, filename)
        dst = os.path.join(VIGOROUS_DIR, filename)
        if os.path.exists(src) and not os.path.exists(dst):
            shutil.copy2(src, dst)

    adgpu_exe = None
    for name in ["adgpu.exe", "ad.exe", "AutoDock-GPU.exe"]:
        src = os.path.join(OLD_DOCK_DIR, name)
        dst = os.path.join(VIGOROUS_DIR, name)
        if os.path.exists(dst):
            adgpu_exe = dst
            break
        elif os.path.exists(src):
            shutil.copy2(src, dst)
            adgpu_exe = dst
            break

    if not adgpu_exe:
        print(f"ERROR: Could not find ad.exe or adgpu.exe in {OLD_DOCK_DIR}!")
        exit()

    # Rebuild maps if the Chlorine (Cl) map for empa.pdbqt is missing
    if not os.path.exists(FLD_FILE) or not os.path.exists(CL_MAP_FILE):
        center_coords = get_active_site_center()
        print(f"Updating 70x70x70 GPF to include Chlorine (Cl) map for Empagliflozin...")
        gpf_content = f"""npts {GRID_NPTS}
gridfld 7VSI_vigorous.maps.fld
spacing {GRID_SPACING}
receptor_types A C HD N NA OA SA
ligand_types A C Cl F Br HD N NA OA S SA
receptor 7VSI_C.pdbqt
gridcenter {center_coords}
smooth 0.5
map 7VSI_vigorous.A.map
map 7VSI_vigorous.C.map
map 7VSI_vigorous.Cl.map
map 7VSI_vigorous.F.map
map 7VSI_vigorous.Br.map
map 7VSI_vigorous.HD.map
map 7VSI_vigorous.N.map
map 7VSI_vigorous.NA.map
map 7VSI_vigorous.OA.map
map 7VSI_vigorous.S.map
map 7VSI_vigorous.SA.map
elecmap 7VSI_vigorous.e.map
dsolvmap 7VSI_vigorous.d.map
dielectric -0.1465
"""
        with open(GPF_FILE, "w") as gf:
            gf.write(gpf_content)

        autogrid_exe = os.path.join(VIGOROUS_DIR, "autogrid4.exe")
        if not os.path.exists(autogrid_exe):
            autogrid_exe = "autogrid4"

        print("Running AutoGrid4 to generate the Cl map (takes ~1 minute)...")
        subprocess.run([autogrid_exe, "-p", "7VSI_vigorous.gpf", "-l", "7VSI_vigorous.glg"], cwd=VIGOROUS_DIR, check=True)
        print("Grid maps updated with Chlorine (Cl)!\n")

    return adgpu_exe


def parse_dlg_and_extract_pose(dlg_path, output_dir, ligand_name):
    if not os.path.exists(dlg_path):
        return None, None, 0

    runs_data = {}
    current_run = None
    current_energy = None
    capture_lines = False
    run_lines = []

    with open(dlg_path, "r", errors="ignore") as f:
        for line in f:
            if line.startswith("DOCKED: MODEL"):
                capture_lines = True
                run_lines = []
                try:
                    current_run = int(line.split("MODEL")[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass

            if "Run = " in line:
                try:
                    current_run = int(line.split("Run = ")[1].split()[0])
                except (IndexError, ValueError):
                    pass

            if capture_lines:
                run_lines.append(line)

            if "Estimated Free Energy of Binding" in line and "=" in line:
                try:
                    current_energy = float(line.split("=")[1].strip().split()[0])
                except (IndexError, ValueError):
                    pass

            if line.startswith("DOCKED: ENDMDL"):
                capture_lines = False
                if current_run is not None and current_energy is not None:
                    runs_data[current_run] = {"energy": current_energy, "lines": run_lines}
                current_energy = None
                run_lines = []

    if not runs_data:
        return None, None, 0

    negative_runs = {r: d["energy"] for r, d in runs_data.items() if d["energy"] < 0.0}
    best_run = min(runs_data.keys(), key=lambda r: runs_data[r]["energy"])
    best_energy = runs_data[best_run]["energy"]

    scores_txt_path = os.path.join(output_dir, f"{ligand_name}_negative_scores.txt")
    with open(scores_txt_path, "w") as sf:
        sf.write(f"Ligand: {ligand_name}\n")
        sf.write(f"Grid Setup: npts 70 70 70 | spacing 0.375 A (26.25 x 26.25 x 26.25 A)\n")
        sf.write(f"Total Completed Runs: {len(runs_data)}\n")
        sf.write(f"Best Binding Energy: {best_energy:.2f} kcal/mol (Run {best_run})\n")
        sf.write(f"Total Runs with Negative Affinity: {len(negative_runs)}\n")
        sf.write("=" * 45 + "\n")
        sf.write("Run Number    Binding Energy (kcal/mol)\n")
        sf.write("-" * 45 + "\n")
        for r_num, data in sorted(runs_data.items(), key=lambda x: x[1]["energy"]):
            if data["energy"] < 0.0:
                sf.write(f"Run {r_num:<10} {data['energy']:>8.2f} kcal/mol\n")

    best_pose_path = os.path.join(output_dir, f"run_{best_run}_best_pose.pdbqt")
    with open(best_pose_path, "w") as pf:
        for raw_line in runs_data[best_run]["lines"]:
            clean = raw_line[8:] if raw_line.startswith("DOCKED: ") else (raw_line[7:] if raw_line.startswith("DOCKED:") else raw_line)
            if not clean.startswith(("USER", "MODEL", "ENDMDL")):
                pf.write(clean)

    return best_energy, best_run, len(negative_runs)


def process_ligand(args):
    ligand_path, adgpu_exe = args
    ligand_filename = os.path.basename(ligand_path)
    ligand_name = os.path.splitext(ligand_filename)[0]

    mol_dir = os.path.join(VIGOROUS_DIR, ligand_name)
    os.makedirs(mol_dir, exist_ok=True)

    resnam_prefix = os.path.join(mol_dir, f"{ligand_name}_vigorous")
    dlg_path = f"{resnam_prefix}.dlg"

    # Automatically skips all 528 already-docked molecules
    if os.path.exists(dlg_path):
        best_energy, best_run, neg_count = parse_dlg_and_extract_pose(dlg_path, mol_dir, ligand_name)
        if best_energy is not None:
            print(f"[{ligand_name}] Skipped (Already Done) -> Best: {best_energy:.2f} kcal/mol (Run {best_run})")
            return [ligand_name, best_energy, best_run, neg_count]

    cmd = [
        adgpu_exe,
        "--ffile", FLD_FILE,
        "--lfile", ligand_path,
        "--nrun", NUM_RUNS,
        "--nev", NUM_EVALS,
        "--resnam", resnam_prefix
    ]

    proc = subprocess.run(cmd, cwd=VIGOROUS_DIR, capture_output=True, text=True)
    best_energy, best_run, neg_count = parse_dlg_and_extract_pose(dlg_path, mol_dir, ligand_name)

    if best_energy is not None:
        print(f"[{ligand_name}] Docked -> Best Energy: {best_energy:.2f} kcal/mol (Run {best_run})")
        return [ligand_name, best_energy, best_run, neg_count]
    else:
        err_msg = [l.strip() for l in (proc.stderr + "\n" + proc.stdout).splitlines() if any(k in l.lower() for k in ["error", "can't", "unrecognized", "missing"])]
        real_err = " | ".join(err_msg) if err_msg else "Execution failed"
        print(f"[{ligand_name}] FAILED -> {real_err}")
        return [ligand_name, "FAILED", "N/A", 0]


def save_summary_csv(results_list):
    valid = [r for r in results_list if isinstance(r[1], (int, float))]
    failed = [r for r in results_list if not isinstance(r[1], (int, float))]
    valid.sort(key=lambda x: x[1])

    with open(SUMMARY_CSV, "w", newline="") as cf:
        writer = csv.writer(cf)
        writer.writerow(["Ligand_Name", "Vigorous_70x70x70_Best_Energy_kcal_mol", "Best_Run_Number", "Runs_With_Negative_Affinity"])
        writer.writerows(valid)
        writer.writerows(failed)


if __name__ == "__main__":
    adgpu_exe = setup_vigorous_environment()

    candidates = (
        glob.glob(os.path.join(LIGANDS_SRC_A, "*.pdbqt")) +
        glob.glob(os.path.join(LIGANDS_SRC_B, "*", "*.pdbqt"))
    )
    for ctrl_path in [os.path.join(VINA_DIR, "empa.pdbqt"), os.path.join(CONTROL_DIR, "empa.pdbqt")]:
        if os.path.exists(ctrl_path):
            candidates.append(ctrl_path)
            break

    filtered = [
        f for f in candidates
        if os.path.isfile(f)
        and not f.endswith("_best_pose.pdbqt")
        and not f.endswith("_out.pdbqt")
        and not os.path.basename(f).startswith("out_")
        and "7VSI" not in os.path.basename(f).upper()
    ]
    unique_ligands = list({os.path.basename(f): f for f in filtered}.values())

    print(f"Found {len(unique_ligands)} ligands. Skipping completed ones and docking remaining...")
    task_args = [(f, adgpu_exe) for f in unique_ligands]
    results_table = []

    with Pool(processes=CORES_TO_USE) as pool:
        for row in pool.imap_unordered(process_ligand, task_args):
            if row is not None:
                results_table.append(row)

    save_summary_csv(results_table)

    print("\n" + "=" * 65)
    print("Screening Updated! Empagliflozin added to master summary:")
    print(SUMMARY_CSV)
    print("=" * 65)