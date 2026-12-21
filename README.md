# Plant Disease Detection and Classification

A bilingual (English/Telugu) web application that analyzes a leaf photograph and predicts one of eight supported plant-health classes using a TensorFlow/Keras CNN.

## MVP scope

| Crop | Supported classes |
|---|---|
| Tomato | Healthy, Early blight, Late blight |
| Potato | Healthy, Early blight, Late blight |
| Bell pepper | Healthy, Bacterial spot |

**Important:** This is an educational decision-support prototype, not a laboratory diagnosis. Predictions can be wrong. Low-confidence results are marked uncertain; verify important decisions with a local agricultural officer or plant pathologist.

## Architecture

- Frontend: HTML, CSS, JavaScript
- Backend: Python 3.12 + Flask
- ML: TensorFlow/Keras CNN; OpenCV image decoding/preprocessing
- Database: MySQL (optional for local inference; required for persistent history)
- Dataset: PlantVillage class-folder dataset; PlantDoc can be used later for external real-world evaluation.

## Run it

Use Python 3.12.

1. `pip install -r requirements.txt`
2. Put these PlantVillage folders in `data/PlantVillage/`: `Pepper,_bell___Bacterial_spot`, `Pepper,_bell___healthy`, `Potato___Early_blight`, `Potato___Late_blight`, `Potato___healthy`, `Tomato___Early_blight`, `Tomato___Late_blight`, `Tomato___healthy`
3. `python training/preprocess.py`
4. `python training/train.py`
5. `python training/evaluate.py`
6. `python app.py`, then open http://127.0.0.1:5000

For history, copy `.env.example` to `.env` and run `database/db.sql` in MySQL.

## Database

MySQL stores prediction history only when `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, and `MYSQL_DATABASE` are configured and the database is reachable. Without MySQL, prediction still works and the history panel displays a helpful message.

## Model evaluation and limitations

- Review the validation accuracy and loss printed by training.
- Test on images not used for training.
- PlantVillage images often have controlled backgrounds. Evaluate separately on PlantDoc or your own field photographs before relying on the system outdoors.
- Confidence is not a calibrated probability of correctness.
- The current MVP supports only the eight classes above. Unrelated leaves, unsupported diseases, poor lighting, and multiple leaves can produce unreliable outputs.

## Roadmap

- [x] Flask upload/prediction API and bilingual starter UI
- [x] CNN training pipeline and evaluation output
- [x] Optional MySQL prediction history
- [x] Dataset folder validation utility
- [ ] Prepare the eight-class dataset locally
- [ ] Train and validate model weights with the selected dataset
- [ ] External evaluation using PlantDoc / field images
- [ ] Add more crops and diseases after collecting balanced data
- [ ] Add authentication and user-specific history

## Dataset

The `data/` and `dataset/` folders are not on GitHub because they contain thousands of images.

1. Download the [PlantVillage dataset](https://github.com/spMohanty/PlantVillage-Dataset).
2. Open `raw/color` and copy the 8 class folders listed under "Run it" into `data/PlantVillage/`.
3. `python training/preprocess.py` creates `dataset/train`, `dataset/validation` and `dataset/test` (70/15/15).

The trained model is not included either. Run `python training/train.py` to create it.

## Results

| Metric (test set, 1,371 images) | Score |
| --- | --- |
| Accuracy | 95.48% |
| Precision (weighted) | 95.45% |
| Recall (weighted) | 95.48% |
| F1-score (weighted) | 95.43% |

The weakest class is Tomato Early blight (82.67% recall). These images were taken in controlled conditions, so accuracy on field photos is likely to be lower.

## License and dataset

Check the license and usage terms of each dataset before redistribution. This repository does not bundle PlantVillage or PlantDoc images.
