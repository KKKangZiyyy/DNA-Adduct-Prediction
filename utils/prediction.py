import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from utils.feature_extract import ChemBERTaFeatureExtractor, mol_from_smiles, smiles_to_morgan


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "app_models.joblib"
DEFAULT_METADATA_PATH = PROJECT_ROOT / "models" / "app_models_metadata.json"


@dataclass
class ModelResult:
    name: str
    prediction: int
    label: str
    score: float
    method: str


class DNAAdductPredictor:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH):
        self.model_path = Path(model_path)
        self.artifact = joblib.load(self.model_path)
        self.feature_columns = self.artifact["feature_columns"]
        self.models = self.artifact["models"]
        model_name = self.artifact.get("chemberta_model_name", "DeepChem/ChemBERTa-77M-MTR")
        self.chemberta = ChemBERTaFeatureExtractor(model_name)
        self.chemberta.load()

    @property
    def basic_features(self) -> List[str]:
        return list(self.feature_columns["basic"])

    @property
    def quantum_features(self) -> List[str]:
        return list(self.feature_columns["quantum"])

    @staticmethod
    def _label(prediction: int) -> str:
        return "可能形成 DNA 加合物" if prediction == 1 else "可能不是 DNA 加合物"

    @staticmethod
    def mol_from_smiles(smiles: str):
        return mol_from_smiles(smiles)

    @staticmethod
    def smiles_to_morgan(smiles: str) -> np.ndarray:
        return smiles_to_morgan(smiles)

    def smiles_to_chemberta(self, smiles: str) -> np.ndarray:
        return self.chemberta.transform(smiles)

    def smiles_to_chemberta_batch(self, smiles_list: List[str], batch_size: int = 8) -> np.ndarray:
        return self.chemberta.transform_batch(smiles_list, batch_size=batch_size)

    def _predict_bundle(self, name: str, x: np.ndarray) -> ModelResult:
        bundle = self.models[name]
        x_ready = x
        pca = bundle.get("pca")
        if pca is not None:
            x_ready = pca.transform(x_ready)

        x_scaled = bundle["scaler"].transform(x_ready)
        model = bundle["model"]
        prediction = int(model.predict(x_scaled)[0])
        score = (
            model.decision_function(x_scaled)
            if bundle["method_code"] == "ocsvm"
            else model.score_samples(x_scaled)
        )
        return ModelResult(
            name=name,
            prediction=prediction,
            label=self._label(prediction),
            score=float(score[0]),
            method=bundle["method"],
        )

    def _predict_trimodal(self, x20: np.ndarray, chem: np.ndarray) -> ModelResult:
        name = "Tri-modal (20-dim+ChemBERTa)"
        bundle = self.models[name]
        prep = bundle["preprocessors"]
        parts = []

        if prep["twenty_w"] != 0:
            q = prep["quantum_scaler"].transform(x20[:, :13]) * prep["twenty_w"]
            b = prep["basic_scaler"].transform(x20[:, 13:]) * prep["twenty_w"]
            parts.extend([q, b])

        if prep["chem_w"] != 0:
            chem_ready = prep["chem_pca"].transform(chem)
            chem_ready = prep["chem_scaler"].transform(chem_ready) * prep["chem_w"]
            parts.append(chem_ready)

        x_ready = np.hstack(parts)
        model = bundle["model"]
        prediction = int(model.predict(x_ready)[0])
        score = (
            model.decision_function(x_ready)
            if bundle["method_code"] == "ocsvm"
            else model.score_samples(x_ready)
        )
        return ModelResult(
            name=name,
            prediction=prediction,
            label=self._label(prediction),
            score=float(score[0]),
            method=bundle["method"],
        )

    def predict_single(
        self,
        smiles: str,
        basic_values: Dict[str, float],
        quantum_values: Dict[str, float],
        chemberta_embedding: Optional[np.ndarray] = None,
    ):
        smiles = smiles.strip()
        if not smiles:
            raise ValueError("请输入 SMILES。")
        if mol_from_smiles(smiles) is None:
            raise ValueError("SMILES 无法被 RDKit 解析，请检查输入格式。")

        basic = np.array([[float(basic_values[name]) for name in self.basic_features]], dtype=float)
        quantum = np.array([[float(quantum_values[name]) for name in self.quantum_features]], dtype=float)
        x20 = np.hstack([quantum, basic])
        chem = chemberta_embedding if chemberta_embedding is not None else self.smiles_to_chemberta(smiles)

        final_result = self._predict_trimodal(x20, chem)
        return {
            "final_prediction": final_result.prediction,
            "final_label": final_result.label,
            "score": final_result.score,
            "method": final_result.method,
            "model_name": final_result.name,
            "result": final_result,
        }


@st.cache_resource(show_spinner=False)
def load_models(model_path: str = str(DEFAULT_MODEL_PATH)) -> DNAAdductPredictor:
    return DNAAdductPredictor(Path(model_path))


@st.cache_data(show_spinner=False)
def load_metadata(metadata_path: str = str(DEFAULT_METADATA_PATH)) -> dict:
    with open(metadata_path, "r", encoding="utf-8") as f:
        return json.load(f)


def required_columns(predictor: DNAAdductPredictor) -> List[str]:
    return ["SMILES"] + predictor.basic_features + predictor.quantum_features


def make_template(predictor: DNAAdductPredictor) -> pd.DataFrame:
    return pd.DataFrame(columns=required_columns(predictor))


def build_feature_dicts(row, predictor: DNAAdductPredictor):
    basic = {name: float(row[name]) for name in predictor.basic_features}
    quantum = {name: float(row[name]) for name in predictor.quantum_features}
    return basic, quantum


def predict_single_molecule(
    predictor: DNAAdductPredictor,
    smiles: str,
    basic_values: Dict[str, float],
    quantum_values: Dict[str, float],
):
    return predictor.predict_single(smiles, basic_values, quantum_values)


def predict_batch_table(predictor: DNAAdductPredictor, input_df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    valid_items = []

    for idx, row in input_df.iterrows():
        try:
            smiles_value = str(row["SMILES"]).strip()
            if mol_from_smiles(smiles_value) is None:
                raise ValueError("SMILES 无法被 RDKit 解析")
            basic, quantum = build_feature_dicts(row, predictor)
            valid_items.append((idx, smiles_value, basic, quantum))
        except Exception as exc:
            rows.append(_failed_row(idx, row.get("SMILES", ""), str(exc)))

    embeddings = {}
    if valid_items:
        smiles_list = [item[1] for item in valid_items]
        emb_matrix = predictor.smiles_to_chemberta_batch(smiles_list, batch_size=8)
        for item, embedding in zip(valid_items, emb_matrix):
            embeddings[item[0]] = embedding.reshape(1, -1)

    for idx, smiles_value, basic, quantum in valid_items:
        try:
            output = predictor.predict_single(
                smiles_value,
                basic,
                quantum,
                chemberta_embedding=embeddings[idx],
            )
            rows.append(
                {
                    "row_id": idx + 1,
                    "SMILES": smiles_value,
                    "prediction_label": output["final_label"],
                    "prediction_code": output["final_prediction"],
                    "model": output["model_name"],
                    "method": output["method"],
                    "score": output["score"],
                    "status": "success",
                    "error_message": "",
                }
            )
        except Exception as exc:
            rows.append(_failed_row(idx, smiles_value, str(exc)))

    result_df = pd.DataFrame(rows).sort_values("row_id").reset_index(drop=True)
    merged_df = input_df.copy()
    merged_df.insert(0, "row_id", range(1, len(merged_df) + 1))
    return merged_df.merge(result_df.drop(columns=["SMILES"]), on="row_id", how="left")


def _failed_row(idx: int, smiles: str, message: str) -> dict:
    return {
        "row_id": idx + 1,
        "SMILES": smiles,
        "prediction_label": "",
        "prediction_code": "",
        "model": "Tri-modal (20-dim+ChemBERTa)",
        "method": "",
        "score": "",
        "status": "failed",
        "error_message": message,
    }
