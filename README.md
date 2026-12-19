# Plant Disease Detection and Classification

A bilingual (English/Telugu) web application that analyzes a leaf photograph and predicts one of seven supported plant-health classes using a TensorFlow/Keras CNN.

## MVP scope

| Crop | Supported classes |
|---|---|
| Tomato | Healthy, Early blight, Late blight |
| Potato | Healthy, Early blight, Late blight |
| Bell pepper | Bacterial spot |

**Important:** This is an educational decision-support prototype, not a laboratory diagnosis. Predictions can be wrong. Low-confidence results are marked uncertain; verify important decisions with a local agricultural officer or plant pathologist.

## Architecture

- Frontend: HTML, CSS, JavaScript
- Backend: Python 3.12 + Flask
- ML: TensorFlow/Keras CNN; OpenCV image decoding/preprocessing
- Database: MySQL (optional for local inference; required for persistent history)
- Dataset: PlantVillage class-folder dataset; PlantDoc can be used later for external real-world evaluation.

## Repository layout

```
app.py                 Flask API and web server
train.py               CNN training/evaluation script
scripts/check_dataset.py Dataset folder validation utility
requirements.txt
.env.example
database/schema.sql
model/README.md
templates/index.html
static/css/style.css
static/js/app.js
```

## Setup

Use Python 3.12 (recommended for the TensorFlow dependency in this project).

1. Create and activate a virtual environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Copy `.env.example` to `.env` and configure MySQL if history is needed.
4. Create the database using `database/schema.sql`.
5. Download the PlantVillage dataset and put the seven supported class folders into `data/PlantVillage/`. Keep dataset files out of Git.
6. Verify the dataset structure and image counts: `python scripts/check_dataset.py --data-dir data/PlantVillage`.
7. Train only after the check passes: `python train.py --data-dir data/PlantVillage --epochs 15`.
8. Start the web app: `python app.py`.
9. Open `http://127.0.0.1:5000`.

The training script writes `model/plant_disease.keras` and `model/class_names.json`. The model file is intentionally not committed: it is a generated binary artifact and must be trained from the dataset.

## Dataset class folder names

The training script uses an explicit seven-class allow-list and ignores other dataset folders. Include all seven folders below (folder spelling must match the source dataset):

- `Tomato___healthy`
- `Tomato___Early_blight`
- `Tomato___Late_blight`
- `Potato___healthy`
- `Potato___Early_blight`
- `Potato___Late_blight`
- `Pepper,_bell___Bacterial_spot`

Training stops with a clear error if any required folder is missing. Make sure all seven folders contain images before training. The class order is fixed in `train.py` and saved with the model so prediction labels stay aligned.

## Database

MySQL stores prediction history only when `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` are configured and the database is reachable. Without MySQL, prediction still works and the history panel displays a helpful message.

## Model evaluation and limitations

- Review the validation accuracy and loss printed by training.
- Test on images not used for training.
- PlantVillage images often have controlled backgrounds. Evaluate separately on PlantDoc or your own field photographs before relying on the system outdoors.
- Confidence is not a calibrated probability of correctness.
- The current MVP supports only the seven classes above. Unrelated leaves, unsupported diseases, poor lighting, and multiple leaves can produce unreliable outputs.

## Roadmap

- [x] Flask upload/prediction API and bilingual starter UI
- [x] CNN training pipeline and evaluation output
- [x] Optional MySQL prediction history
- [x] Dataset folder validation utility
- [ ] Prepare the seven-class dataset locally
- [ ] Train and validate model weights with the selected dataset
- [ ] External evaluation using PlantDoc / field images
- [ ] Add more crops and diseases after collecting balanced data
- [ ] Add authentication and user-specific history

## License and dataset

Check the license and usage terms of each dataset before redistribution. This repository does not bundle PlantVillage or PlantDoc images.
