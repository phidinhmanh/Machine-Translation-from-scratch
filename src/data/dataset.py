"""
Dataset and DataLoader for Translation

Provides PyTorch Dataset and DataLoader for machine translation tasks.
"""

import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from typing import Dict, List, Optional, Union
from datasets import load_dataset

from .tokenizer import SPMTokenizer


class TranslationDataset(Dataset):
    """
    PyTorch Dataset for translation pairs.

    Handles tokenization, truncation, and special token insertion.
    """

    def __init__(
        self,
        dataset,
        tokenizer: SPMTokenizer,
        max_len: int = 128,
        src_lang: str = "en",
        tgt_lang: str = "vi",
    ):
        """
        Args:
            dataset: HuggingFace dataset or list of translation pairs
            tokenizer: SPMTokenizer instance
            max_len: Maximum sequence length
            src_lang: Source language key
            tgt_lang: Target language key
        """
        self.dataset = dataset
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.src_lang = src_lang
        self.tgt_lang = tgt_lang

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.dataset[idx]

        # Handle different dataset formats
        if "translation" in item:
            src_text = item["translation"][self.src_lang]
            tgt_text = item["translation"][self.tgt_lang]
        else:
            src_text = item[self.src_lang]
            tgt_text = item[self.tgt_lang]

        # Tokenize
        src_ids = self.tokenizer.encode(src_text, add_bos=True, add_eos=True)
        tgt_ids = self.tokenizer.encode(tgt_text, add_bos=True, add_eos=True)

        # Truncate if needed (keep EOS at the end)
        if len(src_ids) > self.max_len:
            src_ids = src_ids[: self.max_len - 1] + [self.tokenizer.eos_id]
        if len(tgt_ids) > self.max_len:
            tgt_ids = tgt_ids[: self.max_len - 1] + [self.tokenizer.eos_id]

        return {
            "src_ids": torch.tensor(src_ids, dtype=torch.long),
            "tgt_ids": torch.tensor(tgt_ids, dtype=torch.long),
        }


class CollateFunction:
    """
    Collate function for batching translation samples.

    Handles dynamic padding to batch maximum length.
    """

    def __init__(self, pad_id: int = 0):
        self.pad_id = pad_id

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Collate batch of samples.

        Args:
            batch: List of sample dictionaries

        Returns:
            Dictionary with padded tensors
        """
        src_batch = [item["src_ids"] for item in batch]
        tgt_batch = [item["tgt_ids"] for item in batch]

        # Pad sequences
        src_padded = pad_sequence(
            src_batch, batch_first=True, padding_value=self.pad_id
        )
        tgt_padded = pad_sequence(
            tgt_batch, batch_first=True, padding_value=self.pad_id
        )

        # Create attention masks (1 = real token, 0 = padding)
        src_mask = (src_padded != self.pad_id).long()
        tgt_mask = (tgt_padded != self.pad_id).long()

        return {
            "src_ids": src_padded,
            "tgt_ids": tgt_padded,
            "src_mask": src_mask,
            "tgt_mask": tgt_mask,
        }


def get_dataloader(
    dataset,
    tokenizer: SPMTokenizer,
    batch_size: int = 32,
    max_len: int = 128,
    shuffle: bool = True,
    num_workers: int = 0,
    split: str = "train",
    src_lang: str = "en",
    tgt_lang: str = "vi",
) -> DataLoader:
    """
    Create a DataLoader for translation data.
    """
    # Handle dataset splits - FIXED VERSION
    data_split = dataset  # Default to the dataset itself

    # Case 1: Dataset is a dictionary with split keys
    if isinstance(dataset, dict) and split in dataset:
        data_split = dataset[split]
    # Case 2: Dataset has a 'split' attribute (like HuggingFace datasets.Dataset)
    elif split and hasattr(dataset, split):
        data_split = getattr(dataset, split)
    # Case 3: Dataset is already a single split (list, array, etc.)
    # We'll just use it as-is

    # Create dataset and dataloader
    translation_dataset = TranslationDataset(
        dataset=data_split,  # Use the selected split
        tokenizer=tokenizer,
        max_len=max_len,
        src_lang=src_lang,
        tgt_lang=tgt_lang,
    )

    collate_fn = CollateFunction(pad_id=tokenizer.pad_id)

    dataloader = DataLoader(
        translation_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=True,
    )

    return dataloader


def load_phomt(data_dir: str = "data/PhoMT", detokenization: bool = False):
    """
    Load PhoMT dataset. Downloads from HuggingFace if local files are missing.

    Args:
        data_dir: Directory to store/load PhoMT data

    Returns:
        Dictionary with train/validation/test splits
    """
    import os
    import zipfile

    tokenizer_path = "detokenization" if detokenization else "tokenization"

    # Check if local files exist
    train_en = os.path.join(data_dir, tokenizer_path, "train", "train.en")

    if not os.path.exists(train_en):
        print("📥 Local PhoMT data not found. Downloading from HuggingFace...")

        try:
            # Download from HuggingFace vinai/PhoMT
            from huggingface_hub import hf_hub_download

            os.makedirs(data_dir, exist_ok=True)

            # Download the zip file
            zip_path = hf_hub_download(
                repo_id="vinai/PhoMT",
                filename="PhoMT.zip",
                repo_type="dataset",
                local_dir=data_dir,
            )

            print(f"📦 Extracting {zip_path}...")

            # Extract zip file
            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(data_dir)

            print("✅ PhoMT data downloaded and extracted successfully!")

            # Update paths after extraction (PhoMT.zip extracts to PhoMT/ folder)
            extracted_dir = os.path.join(data_dir, "PhoMT")
            if os.path.exists(extracted_dir):
                # Move contents up one level if needed
                import shutil

                for item in os.listdir(extracted_dir):
                    src = os.path.join(extracted_dir, item)
                    dst = os.path.join(data_dir, item)
                    if not os.path.exists(dst):
                        shutil.move(src, dst)

        except Exception as e:
            print(f"⚠️ Failed to download PhoMT: {e}")

    # Load from local files
    def load_parallel_files(en_path: str, vi_path: str) -> List[Dict]:
        """Load parallel EN-VI files into list of dicts."""
        with open(en_path, "r", encoding="utf-8") as f_en:
            en_lines = f_en.readlines()
        with open(vi_path, "r", encoding="utf-8") as f_vi:
            vi_lines = f_vi.readlines()

        assert len(en_lines) == len(vi_lines), "Parallel file line count mismatch"

        return [
            {"translation": {"en": en.strip(), "vi": vi.strip()}}
            for en, vi in zip(en_lines, vi_lines)
        ]

    splits = {}
    for split_name, folder in [
        ("train", "train"),
        ("validation", "dev"),
        ("test", "test"),
    ]:
        en_file = os.path.join(data_dir, tokenizer_path, folder, f"{folder}.en")
        vi_file = os.path.join(data_dir, tokenizer_path, folder, f"{folder}.vi")

        if os.path.exists(en_file) and os.path.exists(vi_file):
            print(f"  Loading {split_name} from {en_file}")
            splits[split_name] = load_parallel_files(en_file, vi_file)
        else:
            print(f"  Warning: {split_name} files not found at {en_file}")

    return splits
