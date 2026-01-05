import os


root_dir = "/disk/twn/experiment_3/data/CamVid"   
splits = ["train", "val", "test"]
images_folder = "images"
labels_folder = "labels"


for split in splits:
    img_dir = os.path.join(root_dir, images_folder, split)
    label_dir = os.path.join(root_dir, labels_folder, split)
    txt_path = os.path.join(root_dir, f"{split}.txt")

    img_files = sorted(os.listdir(img_dir))

    lines = []
    for img_file in img_files:
        img_path = os.path.join(images_folder, split, img_file)
        name, ext = os.path.splitext(img_file)
        label_file = f"{name}_L{ext}"
        label_path = os.path.join(labels_folder, split, label_file)
        lines.append(f"{img_path} {label_path}")

    with open(txt_path, "w") as f:
        f.write("\n".join(lines))

    print(f"{split}.txt 已生成，共 {len(lines)} 条数据")