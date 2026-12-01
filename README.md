# Skin Cancer Detection

An image classification project for the seven diagnostic categories in the HAM10000 dermatoscopic image dataset. It includes dataset validation, model training/evaluation, and prediction for new images.

> **Medical limitation:** This is an educational machine learning project, not a medical device. Predictions are not a diagnosis and must not guide treatment or replace assessment by a qualified clinician. Performance on this dataset does not establish performance on other cameras, populations, or clinical settings.

## Dataset layout

Place the HAM10000 files in this layout (the image part folders and metadata CSV are included in this repository):

```text
dataset/
  HAM10000_metadata.csv
  HAM10000_images_part_1/*.jpg
  HAM10000_images_part_2/*.jpg
```

The model predicts the metadata labels below. Some categories are much less common than others, so training uses class weights.

| Label | Meaning |
| --- | --- |
| `akiec` | Actinic keratoses and intraepithelial carcinoma |
| `bcc` | Basal cell carcinoma |
| `bkl` | Benign keratosis-like lesions |
| `df` | Dermatofibroma |
| `mel` | Melanoma |
| `nv` | Melanocytic nevi |
| `vasc` | Vascular lesions |

## Setup

Python 3.10 or 3.11 is recommended. TensorFlow installation options vary by operating system and hardware; install the TensorFlow build supported by your platform, then install the remaining dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, activate with `source .venv/bin/activate`.

## Check the dataset

```powershell
python check_dataset.py
```

To decode every JPEG and detect corrupt images as well:

```powershell
python check_dataset.py --verify-images
```

## Train and evaluate

```powershell
python train.py
```

Training uses an ImageNet-pretrained MobileNetV2 with a 7-class diagnosis head and a separate cancer-associated head. It first freezes the image backbone, then fine-tunes only its last few layers at a low learning rate. This usually converges faster than training the full network from scratch. ImageNet weights are downloaded the first time if they are not already cached. The grouped split keeps every image of one lesion in the same split and approximates the overall class proportions. Outputs go to `models/`:

- `skin_cancer_model.keras` — best validation-loss checkpoint
- `model_config.json` — class order and input size used for inference
- `metrics.json` — held-out test metrics, per-class report, binary sensitivity/specificity, and confusion matrices
- `training_history.csv` — epoch-by-epoch training history

Default retraining:

```powershell
.\venv\Scripts\python.exe train.py
```

For a quicker CPU experiment, reduce image size and backbone width, or skip fine-tuning. This may lower accuracy, so compare the held-out metrics:

```powershell
.\venv\Scripts\python.exe train.py --image-size 128 --alpha 0.5 --head-epochs 5 --fine-tune-epochs 0
```

Use `--weights none` to avoid downloading ImageNet weights; random initialization usually takes longer to reach good accuracy. A TensorFlow-compatible GPU can speed up training.

To train a final model using every image, add `--all-data`. This mode does not reserve validation or test images, so its reported training metrics are in-sample and must not be treated as an estimate of performance on new images. Save it to a separate directory to preserve the evaluated model:

```powershell
.\venv\Scripts\python.exe train.py --all-data --image-size 224 --alpha 1.0 --head-epochs 25 --fine-tune-epochs 20 --fine-tune-layers 80 --batch-size 16 --patience 7 --output models\all_data
```

The resulting model can be used with `python predict.py image.jpg --model-dir models/all_data` or by pointing the website's `MODEL_DIR` setting at that directory.

The separate head is trained to distinguish `akiec`, `bcc`, and `mel` (cancer-associated/pre-cancerous categories) from `bkl`, `df`, `nv`, and `vasc` (benign categories). It reports model scores for both groups. These scores are not calibrated clinical probabilities, and a benign-category result does **not** prove that cancer is absent. Restart Django after retraining so its cached model reloads.

## Predict

After training, pass one or more JPEG/PNG images:

```powershell
python predict.py path\to\lesion.jpg
python predict.py image1.jpg image2.jpg --top-k 7
```

Each result includes the top diagnosis classes plus the separate benign-versus-cancer-associated model output when a retrained two-head model is installed. These scores are not calibrated clinical probabilities and cannot rule cancer in or out.

## Run the Django + React website

The web app uses the model files under `models/`. Install the Python dependencies from the project root and install the frontend packages:

```powershell
cd C:\Users\hardi\Desktop\skin_cancer_detection
.\venv\Scripts\python.exe -m pip install -r requirements.txt
cd web\frontend
npm.cmd install
```

Open two PowerShell terminals from the project root. In the first, start Django:

```powershell
cd C:\Users\hardi\Desktop\skin_cancer_detection\web\backend
..\..\venv\Scripts\python.exe manage.py runserver 127.0.0.1:8000
```

In the second, start Vite:

```powershell
cd C:\Users\hardi\Desktop\skin_cancer_detection\web\frontend
npm.cmd run dev
```

Open the local URL printed by Vite (normally `http://127.0.0.1:5173`). Upload a JPEG, PNG, or WebP image up to 10 MB. Django serves the `/api/health/` and `/api/predict/` endpoints; Vite proxies API requests to Django during local development. `npm run build` creates a production frontend bundle in `web/frontend/dist/`.

The development server is intended for local research use. Do not expose it to the public internet as configured. A production deployment needs secure settings, authentication/rate limiting, a production web server, and clinical validation before any clinical use.

## Project files

- `check_dataset.py` validates metadata, image coverage, label counts, and optionally JPEG integrity.
- `train.py` builds input pipelines, trains the CNN, and writes evaluation artifacts.
- `predict.py` loads a saved model and predicts on image files.
