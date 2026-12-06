import gc
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
from mtcnn.core.detect import create_mtcnn_net, MtcnnDetector

try:
    import torch
except ImportError:
    torch = None


def compute_iou(box_a, box_b):
    """Calcule l'IoU entre deux boîtes [x1, y1, x2, y2]."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])

    inter_w = max(0.0, x2 - x1)
    inter_h = max(0.0, y2 - y1)
    inter_area = inter_w * inter_h

    area_a = max(0.0, box_a[2] - box_a[0]) * max(0.0, box_a[3] - box_a[1])
    area_b = max(0.0, box_b[2] - box_b[0]) * max(0.0, box_b[3] - box_b[1])
    union_area = area_a + area_b - inter_area

    if union_area <= 0:
        return 0.0
    return inter_area / union_area


def compute_pr_and_ap(all_scores, all_is_tp, total_gt):
    """Calcule la courbe Précision-Rappel et l'Average Precision (AP)."""
    if total_gt == 0 or len(all_scores) == 0:
        return np.array([0.0]), np.array([0.0]), 0.0

    scores = np.array(all_scores, dtype=np.float32)
    is_tp = np.array(all_is_tp, dtype=np.float32)

    # Tri global de toutes les détections par score décroissant
    order = np.argsort(-scores)
    is_tp = is_tp[order]
    is_fp = 1.0 - is_tp

    cum_tp = np.cumsum(is_tp)
    cum_fp = np.cumsum(is_fp)

    recalls = cum_tp / total_gt
    precisions = cum_tp / np.maximum(cum_tp + cum_fp, 1e-12)

    # Enveloppe monotone (méthode standard PASCAL VOC / WIDER FACE)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    # Aire sous la courbe (AP)
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    return recalls, precisions, ap


def load_val_annotations(val_txt_path):
    """Lit anno_val.txt au format : chemin x1 y1 x2 y2 [x1 y1 x2 y2 ...]"""
    dataset = []
    with open(val_txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            img_path = parts[0]
            coords = list(map(float, parts[1:]))
            gt_boxes = np.array(coords, dtype=np.float32).reshape(-1, 4)
            dataset.append((img_path, gt_boxes))
    return dataset


def evaluate_mtcnn(
    exp_name,
    pnet_path,
    rnet_path,
    onet_path,
    val_data,
    iou_threshold=0.5,
    min_face_size=80,
    use_cuda=True,
):
    """Évalue un ensemble (P-Net, R-Net, O-Net) en ignorant les visages < min_face_size."""
    pnet, rnet, onet = create_mtcnn_net(
        p_model_path=pnet_path,
        r_model_path=rnet_path,
        o_model_path=onet_path,
        use_cuda=use_cuda,
    )
    detector = MtcnnDetector(pnet=pnet, rnet=rnet, onet=onet, min_face_size=min_face_size)

    total_tp = 0
    total_fp = 0
    total_fn = 0
    total_gt = 0
    ignored_gt = 0
    matched_ious = []

    # Pour la courbe Précision-Rappel
    all_scores = []
    all_is_tp = []

    for img_path, gt_boxes in tqdm(val_data, desc=f"Évaluation [{exp_name}]"):
        if not os.path.exists(img_path):
            continue

        img = cv2.imread(img_path)
        if img is None:
            continue

        # 1. Filtrer les boîtes vérité terrain (format [x1, y1, x2, y2]) < min_face_size
        gt_boxes = np.asarray(gt_boxes, dtype=np.float32)
        if len(gt_boxes) > 0:
            gt_widths = gt_boxes[:, 2] - gt_boxes[:, 0]
            gt_heights = gt_boxes[:, 3] - gt_boxes[:, 1]
            valid_gt_mask = (gt_widths >= min_face_size) & (gt_heights >= min_face_size)
            ignored_gt += int(np.sum(~valid_gt_mask))
            gt_boxes = gt_boxes[valid_gt_mask]

        total_gt += len(gt_boxes)
        bboxs, _ = detector.detect_face(img)

        if bboxs is None or len(bboxs) == 0:
            total_fn += len(gt_boxes)
            continue

        # 2. Filtrer aussi les prédictions < min_face_size (pour éviter des FP injustes)
        pred_widths = bboxs[:, 2] - bboxs[:, 0]
        pred_heights = bboxs[:, 3] - bboxs[:, 1]
        valid_pred_mask = (pred_widths >= min_face_size) & (pred_heights >= min_face_size)
        bboxs = bboxs[valid_pred_mask]

        if len(bboxs) == 0:
            total_fn += len(gt_boxes)
            continue

        order = np.argsort(-bboxs[:, 4])
        pred_boxes = bboxs[order, :4]
        pred_scores = bboxs[order, 4]

        gt_matched = np.zeros(len(gt_boxes), dtype=bool)
        tp = 0
        fp = 0

        for pred_box, score in zip(pred_boxes, pred_scores):
            best_iou = 0.0
            best_gt_idx = -1

            for idx, gt_box in enumerate(gt_boxes):
                if gt_matched[idx]:
                    continue
                iou = compute_iou(pred_box, gt_box)
                if iou > best_iou:
                    best_iou = iou
                    best_gt_idx = idx

            all_scores.append(float(score))
            if best_iou >= iou_threshold and best_gt_idx != -1:
                gt_matched[best_gt_idx] = True
                tp += 1
                matched_ious.append(best_iou)
                all_is_tp.append(1)
            else:
                fp += 1
                all_is_tp.append(0)

        fn = int(np.sum(~gt_matched))
        total_tp += tp
        total_fp += fp
        total_fn += fn

    # Libération de la mémoire GPU entre chaque modèle
    del detector, pnet, rnet, onet
    gc.collect()
    if use_cuda and torch is not None and torch.cuda.is_available():
        torch.cuda.empty_cache()

    precision = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    recall = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1_score = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )
    mean_iou = float(np.mean(matched_ious)) if matched_ious else 0.0
    pr_recalls, pr_precisions, ap = compute_pr_and_ap(all_scores, all_is_tp, total_gt)

    result = {
        "name": exp_name,
        "num_images": len(val_data),
        "total_gt": total_gt,
        "ignored_gt": ignored_gt,
        "tp": total_tp,
        "fp": total_fp,
        "fn": total_fn,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "mean_iou": mean_iou,
        "ap": ap,
        "pr_recalls": pr_recalls,
        "pr_precisions": pr_precisions,
    }

    print("\n" + "=" * 50)
    print(f"Modèle : {exp_name} ({len(val_data)} images, IoU >= {iou_threshold}, taille >= {min_face_size}px)")
    print("=" * 50)
    print(f"Visages évalués     : {total_gt} (ignorés < {min_face_size}px : {ignored_gt})")
    print(f"Vrais Positifs (TP) : {total_tp}")
    print(f"Faux Positifs  (FP) : {total_fp}")
    print(f"Faux Négatifs  (FN) : {total_fn}")
    print("-" * 50)
    print(f"Précision           : {precision * 100:.2f} %")
    print(f"Rappel (Recall)     : {recall * 100:.2f} %")
    print(f"F1-Score            : {f1_score * 100:.2f} %")
    print(f"Average Precision   : {ap * 100:.2f} %")
    print(f"IoU moyen (sur TP)  : {mean_iou:.4f}")
    print("=" * 50)

    return result


def print_summary_table(results):
    """Affiche un tableau récapitulatif de tous les modèles évalués."""
    print("\n" + "=" * 106)
    print("RÉCAPITULATIF COMPARATIF")
    print("=" * 106)
    header = (
        f"{'Expérience':<25} | {'TP':>7} | {'FP':>7} | {'FN':>7} | "
        f"{'Précision':>9} | {'Rappel':>8} | {'F1-Score':>8} | {'AP':>8} | {'IoU moy.':>8}"
    )
    print(header)
    print("-" * 106)
    for r in results:
        print(
            f"{r['name']:<25} | {r['tp']:>7} | {r['fp']:>7} | {r['fn']:>7} | "
            f"{r['precision']*100:>8.2f}% | {r['recall']*100:>7.2f}% | "
            f"{r['f1_score']*100:>7.2f}% | {r['ap']*100:>7.2f}% | {r['mean_iou']:>8.4f}"
        )
    print("=" * 106)


def plot_results(results, output_dir="eval_results"):
    """Génère et sauvegarde les graphiques comparatifs pour les N modèles."""
    os.makedirs(output_dir, exist_ok=True)

    names = [r["name"] for r in results]
    x = np.arange(len(names))

    # --- Graphique 1 : Précision, Rappel, F1-Score, AP et IoU moyen (%) ---
    precisions = [r["precision"] * 100 for r in results]
    recalls = [r["recall"] * 100 for r in results]
    f1s = [r["f1_score"] * 100 for r in results]
    aps = [r["ap"] * 100 for r in results]
    ious = [r["mean_iou"] * 100 for r in results]

    width = 0.16
    fig, ax = plt.subplots(figsize=(max(9, len(names) * 2.8), 6))

    bars1 = ax.bar(x - 2 * width, precisions, width, label="Précision (%)")
    bars2 = ax.bar(x - 1 * width, recalls, width, label="Rappel (%)")
    bars3 = ax.bar(x + 0 * width, f1s, width, label="F1-Score (%)")
    bars4 = ax.bar(x + 1 * width, aps, width, label="AP (%)")
    bars5 = ax.bar(x + 2 * width, ious, width, label="IoU moyen (%)")

    ax.set_ylabel("Score (%)")
    ax.set_title("Comparaison des métriques MTCNN par entraînement")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.set_ylim(0, 112)
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    for bars in (bars1, bars2, bars3, bars4, bars5):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.1f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=7.5,
            )

    plt.tight_layout()
    metrics_path = os.path.join(output_dir, "comparaison_metriques.png")
    plt.savefig(metrics_path, dpi=300)
    plt.close(fig)

    # --- Graphique 2 : Répartition TP / FP / FN ---
    tps = [r["tp"] for r in results]
    fps = [r["fp"] for r in results]
    fns = [r["fn"] for r in results]

    width_cnt = 0.25
    fig, ax = plt.subplots(figsize=(max(8, len(names) * 2.2), 6))

    b_tp = ax.bar(x - width_cnt, tps, width_cnt, label="Vrais Positifs (TP)", color="#2ca02c")
    b_fp = ax.bar(x, fps, width_cnt, label="Faux Positifs (FP)", color="#d62728")
    b_fn = ax.bar(x + width_cnt, fns, width_cnt, label="Faux Négatifs (FN)", color="#ff7f0e")

    ax.set_ylabel("Nombre de détections")
    ax.set_title("Comparaison TP / FP / FN par entraînement")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=15, ha="right")
    ax.grid(axis="y", linestyle="--", alpha=0.5)
    ax.legend()

    for bars in (b_tp, b_fp, b_fn):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{int(h)}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    plt.tight_layout()
    counts_path = os.path.join(output_dir, "comparaison_tp_fp_fn.png")
    plt.savefig(counts_path, dpi=300)
    plt.close(fig)

    # --- Graphique 3 : Courbe Précision-Rappel (PR) ---
    fig, ax = plt.subplots(figsize=(8, 6))
    for r in results:
        ax.plot(
            r["pr_recalls"],
            r["pr_precisions"],
            linewidth=2,
            label=f"{r['name']} (AP = {r['ap'] * 100:.2f}%)",
        )

    ax.set_xlabel("Rappel (Recall)")
    ax.set_ylabel("Précision (Precision)")
    ax.set_title("Courbe Précision-Rappel par entraînement")
    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.05)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")

    plt.tight_layout()
    pr_path = os.path.join(output_dir, "courbe_precision_rappel.png")
    plt.savefig(pr_path, dpi=300)
    plt.close(fig)

    print(f"\nGraphiques sauvegardés dans '{output_dir}/' :")
    print(f" - {metrics_path}")
    print(f" - {counts_path}")
    print(f" - {pr_path}")


if __name__ == "__main__":
    EXPERIMENTS = [
        {
            "name": "exp_01_baseline",
            "pnet": "./model_store/exp_01_baseline/pnet_epoch_10.pt",
            "rnet": "./model_store/exp_01_baseline/rnet_epoch_10.pt",
            "onet": "./model_store/exp_01_baseline/onet_epoch_12.pt",
        },
        {
            "name": "exp_02_lr_ajuste",
            "pnet": "./model_store/exp_02_moin/pnet_epoch_12.pt",
            "rnet": "./model_store/exp_02_moin/rnet_epoch_12.pt",
            "onet": "./model_store/exp_02_moin/onet_epoch_14.pt",
        },
    ]

    VAL_TXT_PATH = "anno_store/anno_val.txt"
    IOU_THRESHOLD = 0.5
    USE_CUDA = True
    MAX_IMAGES = None

    val_data = load_val_annotations(VAL_TXT_PATH)
    if MAX_IMAGES is not None:
        val_data = val_data[:MAX_IMAGES]

    all_results = []
    for exp in EXPERIMENTS:
        res = evaluate_mtcnn(
            exp_name=exp["name"],
            pnet_path=exp["pnet"],
            rnet_path=exp["rnet"],
            onet_path=exp["onet"],
            val_data=val_data,
            iou_threshold=IOU_THRESHOLD,
            use_cuda=USE_CUDA,
        )
        all_results.append(res)

    print_summary_table(all_results)
    plot_results(all_results, output_dir="eval_results")