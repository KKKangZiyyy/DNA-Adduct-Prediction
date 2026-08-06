import os
from pathlib import Path
from typing import List

import numpy as np
import torch
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from transformers import AutoModel, AutoTokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHEMBERTA_CACHE_DIR = PROJECT_ROOT / "models" / "chemberta"


def mol_from_smiles(smiles: str):
    return Chem.MolFromSmiles(smiles)


def smiles_to_morgan(smiles: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("SMILES 无法被 RDKit 解析，请检查输入格式。")

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    arr = np.zeros((2048,), dtype=np.int8)
    DataStructs.ConvertToNumpyArray(fp_gen.GetFingerprint(mol), arr)
    return arr.astype(np.float32).reshape(1, -1)


class ChemBERTaFeatureExtractor:
    def __init__(self, model_name: str, cache_dir: os.PathLike = CHEMBERTA_CACHE_DIR):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._tokenizer = None
        self._model = None

    def load(self):
        if self._tokenizer is not None and self._model is not None:
            return

        kwargs = {}
        if self.cache_dir.exists():
            kwargs = {
                "cache_dir": str(self.cache_dir),
                "local_files_only": True,
            }

        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name, **kwargs)
        self._model = (
            AutoModel.from_pretrained(self.model_name, use_safetensors=False, **kwargs)
            .to(self.device)
            .eval()
        )

    @staticmethod
    def _mean_pooling(token_embeds, attention_mask):
        mask = attention_mask.unsqueeze(-1).expand(token_embeds.size()).float()
        return torch.sum(token_embeds * mask, dim=1) / torch.clamp(mask.sum(dim=1), min=1e-9)

    def transform(self, smiles: str) -> np.ndarray:
        return self.transform_batch([smiles])

    def transform_batch(self, smiles_list: List[str], batch_size: int = 8) -> np.ndarray:
        self.load()
        embeddings = []

        for start in range(0, len(smiles_list), batch_size):
            batch = smiles_list[start : start + batch_size]
            encoded = self._tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=64,
            )
            input_ids = encoded["input_ids"].to(self.device)
            attention_mask = encoded["attention_mask"].to(self.device)

            with torch.no_grad():
                output = self._model(input_ids=input_ids, attention_mask=attention_mask)
                embedding = self._mean_pooling(output.last_hidden_state, attention_mask)

            embeddings.append(embedding.cpu().numpy())

        return np.vstack(embeddings)
