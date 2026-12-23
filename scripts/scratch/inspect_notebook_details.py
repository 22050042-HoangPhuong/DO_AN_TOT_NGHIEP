import json

for nb_name in ["TRAIN_YOLO_V11.ipynb", "train_license_plate_yolo11.ipynb", "DO_AN_TOT_NGHIEP.ipynb"]:
    path = f"d:/PhanTichVideoNganPhatHienPhatNguoiKhongDoiNon/external_colab/{nb_name}"
    print(f"\n==================== DETAILED INSPECT: {nb_name} ====================")
    with open(path, "r", encoding="utf-8") as f:
        nb = json.load(f)
    for i, c in enumerate(nb["cells"]):
        src = "".join(c.get("source", []))
        if any(w in src.lower() for w in ["model.train", "yaml", "dataset", "mAP", "epoch", "optimizer", "ocr", "batch", "lr0", "val"]):
            print(f"\n[Cell {i} ({c.get('cell_type')})]")
            print(src[:600])
        # Also print any outputs containing metrics
        for out in c.get("outputs", []):
            txt = "".join(out.get("text", []))
            if any(w in txt for w in ["mAP50", "all", "results.png", "val:"]):
                print(f"[Output Cell {i}]")
                lines = [l for l in txt.split("\n") if any(k in l for k in ["mAP", "all", "helmet", "plate", "no_helmet", "Epoch", "Speed"])]
                for l in lines[:10]:
                    print("   >", l)
