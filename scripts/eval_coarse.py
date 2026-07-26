"""Quick test-set evaluation for coarse model."""
import torch, json, os, sys, argparse
from pathlib import Path
from PIL import Image, ImageEnhance, ImageOps
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from deployment.label_studio_backend.corner_net import CornerNet

project_root = Path(__file__).resolve().parent.parent
images_dir = project_root / "data" / "raw_cropped"

def main():
    parser = argparse.ArgumentParser(description="Evaluate coarse model")
    parser.add_argument("--corner-only", action="store_true",
                        help="Evaluate corner-only model (no orientation), use _h splits")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.corner_only:
        model = CornerNet(num_outputs=8, num_orientations=0, pretrained=False, legacy_mode=False)
    else:
        model = CornerNet(num_outputs=8, pretrained=False, legacy_mode=False)

    state = torch.load(project_root / "models" / "checkpoints" / "coarse_best.pth",
                        map_location=device, weights_only=True)
    model.load_state_dict(state, strict=False)
    model.eval().to(device)

    suffix = "_h" if args.corner_only else ""
    with open(project_root / "data" / "splits" / f"test{suffix}.json", encoding="utf-8") as f:
        test_data = json.load(f)

    print(f"Evaluating {len(test_data)} samples (corner_only={args.corner_only})")

    all_corner_errs = []
    all_ori_correct = 0
    all_ori_count = 0
    per_corner_errs = [[] for _ in range(4)]

    for sample in test_data:
        img_path = images_dir / os.path.basename(sample["img"])
        image = Image.open(img_path).convert("RGB")
        image = ImageOps.exif_transpose(image)
        image = image.convert("L").convert("RGB")
        image = ImageEnhance.Contrast(image).enhance(1.3)
        image = image.resize((256, 256), Image.BILINEAR)
        img_np = np.array(image).astype(np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1)).unsqueeze(0).to(device)

        corners_gt = []
        for kp in sample["kp-1"][:4]:
            corners_gt.extend([kp["x"] / 100.0, kp["y"] / 100.0])
        corners_gt_t = torch.tensor([corners_gt], dtype=torch.float32, device=device)
        ori_gt = float(sample.get("orientation", 0))

        with torch.no_grad():
            out = model(img_tensor)
        corners_pred = out["corners"]

        err = ((corners_pred - corners_gt_t).abs() * 256.0).mean().item()
        all_corner_errs.append(err)

        for c in range(4):
            c_err = ((corners_pred[0, c*2:c*2+2] - corners_gt_t[0, c*2:c*2+2]).abs() * 256.0).mean().item()
            per_corner_errs[c].append(c_err)

        if "orientation" in out and out["orientation"].numel() > 0:
            ori_pred = out["orientation"].item()
            ori_pred_label = 1 if ori_pred > 0.5 else 0
            if ori_pred_label == int(ori_gt):
                all_ori_correct += 1
            all_ori_count += 1

    errs = np.array(all_corner_errs)
    print(f"\n{'='*50}")
    print(f"Test Set Evaluation (256px scale)")
    print(f"{'='*50}")
    print(f"Samples: {len(errs)}")
    print(f"Corner Error — mean: {errs.mean():.2f} px | median: {np.median(errs):.2f} px")
    print(f"Corner Error — std: {errs.std():.2f} px | P90: {np.percentile(errs, 90):.2f} px")
    print(f"Corner Error — P95: {np.percentile(errs, 95):.2f} px | max: {errs.max():.2f} px")

    corner_names = ["↖TL", "↗TR", "↙BL", "↘BR"]
    for c in range(4):
        ce = np.array(per_corner_errs[c])
        print(f"  {corner_names[c]}: mean={ce.mean():.2f}px  median={np.median(ce):.2f}px")

    if all_ori_count > 0:
        print(f"\nOrientation Accuracy: {all_ori_correct/all_ori_count:.4f} ({all_ori_correct}/{all_ori_count})")
    else:
        print(f"\nOrientation: skipped (corner-only model)")

    for threshold in [5, 10, 15, 20, 30, 50]:
        pct = (errs < threshold).mean() * 100
        print(f"  Samples < {threshold}px: {pct:.1f}%")

if __name__ == "__main__":
    main()
