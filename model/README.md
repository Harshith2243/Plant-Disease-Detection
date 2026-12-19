# Model artifacts

The trained model is generated locally and is deliberately excluded from Git.

After placing the supported PlantVillage class folders under `data/PlantVillage/`, run:

```bash
python train.py --data-dir data/PlantVillage --epochs 15
```

This creates:

- `model/plant_disease.keras`: trained Keras model
- `model/class_names.json`: output-index-to-class mapping

Do not deploy the app as a working classifier until both files exist and the model has been evaluated on held-out images. The Flask app safely reports that the model is not trained yet.
