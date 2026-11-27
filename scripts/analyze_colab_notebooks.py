import os
import json
import glob

notebook_dir = "d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/external_colab"

for nb_path in glob.glob(f"{notebook_dir}/*.ipynb"):
    fname = os.path.basename(nb_path)
    print(f"\n========================================================")
    print(f"NOTEBOOK: {fname}")
    print(f"========================================================")
    try:
        with open(nb_path, "r", encoding="utf-8") as f:
            nb = json.load(f)
        
        cells = nb.get("cells", [])
        code_cells = [c for c in cells if c.get("cell_type") == "code"]
        print(f"Total cells: {len(cells)}, Code cells: {len(code_cells)}")
        
        for idx, c in enumerate(code_cells):
            src = "".join(c.get("source", []))
            # Search for interesting keywords
            keywords = ["yolo", "train", "data", "yaml", "model", "epochs", "classes", "mAP", "ocr", "plate", "helmet", "roboflow", "drive.mount"]
            if any(k in src.lower() for k in keywords):
                # Print non-trivial snippet
                lines = [l.strip() for l in src.split("\n") if l.strip() and not l.strip().startswith("#")]
                relevant_lines = [l for l in lines if any(k in l.lower() for k in ["train", "yolo", "epochs", "batch", "imgsz", "data=", "model=", "names", "classes", "roboflow", "ocr", "detect"])]
                if relevant_lines:
                    print(f"\n--- Code Cell #{idx+1} ---")
                    for l in relevant_lines[:10]:
                        print("  ", l)

        # Check outputs for metrics (mAP, results)
        for idx, c in enumerate(code_cells):
            outputs = c.get("outputs", [])
            for out in outputs:
                text = "".join(out.get("text", []))
                if any(m in text for m in ["mAP50", "all", "epochs", "results.png", "best.pt"]):
                    print(f"\n--- Output in Cell #{idx+1} ---")
                    out_lines = [l.strip() for l in text.split("\n") if any(m in l for m in ["mAP", "Class", "all", "helmet", "plate", "no_helmet", "Epoch", "Speed"])]
                    for l in out_lines[:8]:
                        print("   [Metric]", l)

    except Exception as e:
        print(f"Error parsing {fname}: {e}")
