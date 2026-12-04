import os

def convert_wider_split(gt_txt_path, images_root_dir, output_txt_path):
    with open(gt_txt_path, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f.readlines()]

    idx = 0
    total_images = 0
    with open(output_txt_path, "w", encoding="utf-8") as out:
        while idx < len(lines):
            img_rel_path = lines[idx]
            idx += 1
            num_faces = int(lines[idx])
            idx += 1

            boxes = []
            # Cas particulier WIDER FACE : si num_faces == 0, il y a quand même 1 ligne factice à sauter
            if num_faces == 0:
                idx += 1
                continue

            for _ in range(num_faces):
                parts = list(map(int, lines[idx].split()[:4]))
                idx += 1
                x1, y1, w, h = parts
                if w > 0 and h > 0:
                    x2 = x1 + w
                    y2 = y1 + h
                    boxes.extend([str(x1), str(y1), str(x2), str(y2)])

            if boxes:
                full_img_path = os.path.join(images_root_dir, img_rel_path).replace("\\", "/")
                out.write(f"{full_img_path} {' '.join(boxes)}\n")
                total_images += 1

    print(f"Généré {output_txt_path} : {total_images} images valides.")

# 1. Conversion de l'ensemble d'entraînement
convert_wider_split(
    gt_txt_path="data_set/face_detection/wider_face_split/wider_face_train_bbx_gt.txt",
    images_root_dir="data_set/face_detection/WIDER_train/images",
    output_txt_path="anno_store/anno_train.txt"
)

# 2. Conversion de l'ensemble de validation
convert_wider_split(
    gt_txt_path="data_set/face_detection/wider_face_split/wider_face_val_bbx_gt.txt",
    images_root_dir="data_set/face_detection/WIDER_val/images",
    output_txt_path="anno_store/anno_val.txt"
)