Put the downloaded real-photo datasets here, ONE FOLDER (or .zip) PER DATASET.
The folder name must start with the dataset key from real_datasets.yaml, e.g.

    datasets_raw/bottle_cap_defect_2/           (Roboflow export, YOLOv8 format: data.yaml, train/, valid/, test/)
    datasets_raw/bottle_defect1.v1i.yolov8.zip  (a zip is fine, it is extracted automatically)
    datasets_raw/pku_goodsad/                   (drink_bottle/, food_bottle/ ... MVTec-AD layout)

Then:  python main.py real-prepare
See the README of the project for download links and licences.
