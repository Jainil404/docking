import os, re

print("=== SEARCHING FOR EMPAGLIFLOZIN REDOCKING RMSD ===")
for root, dirs, files in os.walk(r"C:\M.dock"):
    for f in files:
        if f.endswith(".dlg") and any(k in f.lower() for k in ["empa", "control", "7vsi", "ref", "dock"]):
            path = os.path.join(root, f)
            with open(path, "r", errors="ignore") as fp:
                content = fp.read()
            
            # Look for the AutoDock RMSD Table
            if "RMSD TABLE" in content:
                print(f"\nFound RMSD Table in: {path}")
                lines = content.splitlines()
                for i, line in enumerate(lines):
                    if "RMSD TABLE" in line:
                        for j in range(i, min(i + 20, len(lines))):
                            print("  ", lines[j])
                        break