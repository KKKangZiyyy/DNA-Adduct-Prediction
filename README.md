# DNA Adduct Prediction

Streamlit web app for predicting small-molecule DNA adduct formation tendency from SMILES, physicochemical descriptors, quantum descriptors, and ChemBERTa molecular embeddings.

## Streamlit Cloud entry

Use `app.py` as the Streamlit entry file.

```bash
streamlit run app.py
```

## Project structure

```text
.
├── app.py
├── models/
│   ├── app_models.joblib
│   ├── app_models_metadata.json
│   └── chemberta/
├── utils/
│   ├── __init__.py
│   ├── feature_extract.py
│   └── prediction.py
├── requirements.txt
└── README.md
```

Additional research, data-processing, and model-training scripts are kept in the root directory and `data/` for reproducibility.

## Runtime flow

1. `app.py` receives user input and displays results.
2. `utils.prediction.load_models()` loads `models/app_models.joblib` with `st.cache_resource`.
3. `utils.feature_extract.ChemBERTaFeatureExtractor` converts SMILES to ChemBERTa embeddings.
4. `utils.prediction.DNAAdductPredictor` preserves the original feature order, scaler/PCA transforms, and Tri-modal prediction path.
5. Single-molecule and batch prediction results are returned to the Streamlit page.

## Input columns for batch prediction

Batch CSV or Excel files must include:

- `SMILES`
- Basic physicochemical columns listed in `models/app_models_metadata.json`
- Quantum descriptor columns listed in `models/app_models_metadata.json`

The app provides a downloadable CSV template from the batch prediction tab.

## Deployment notes

- Keep `models/app_models.joblib` available in the repository or deployment artifact.
- Keep `models/chemberta/` if you want fully local ChemBERTa loading. If the directory is absent, Transformers will try to download `DeepChem/ChemBERTa-77M-MTR` during first use.
- Streamlit caches the predictor object, so the trained artifact and ChemBERTa model are initialized once per app session lifecycle instead of on every prediction click.
- This tool is developed for academic research purposes only. Predictions should not be considered as clinical or regulatory assessments.
