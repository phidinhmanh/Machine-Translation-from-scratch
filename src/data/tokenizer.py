"""
SentencePiece Tokenizer Wrapper

Provides utilities for training and using SPM tokenizer.
"""

import sentencepiece as spm
import os
from typing import List, Optional, Union
from pathlib import Path


class SPMTokenizer:
    """
    SentencePiece tokenizer wrapper with convenient methods.

    Features:
    - Encode/decode text to/from token IDs
    - Handle special tokens (BOS, EOS, PAD, UNK)
    - Batch processing support
    """

    # Special token IDs (configured during SPM training)
    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3

    def __init__(self, model_path: str):
        """
        Initialize tokenizer from trained model.

        Args:
            model_path: Path to .model file
        """
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(model_path)

        # Verify special token IDs
        self._verify_special_tokens()

    def _verify_special_tokens(self):
        """Verify special token IDs match expected values."""
        assert self.sp.pad_id() == self.PAD_ID or self.sp.pad_id() == -1, (
            f"PAD ID mismatch: expected {self.PAD_ID}, got {self.sp.pad_id()}"
        )
        assert self.sp.unk_id() == self.UNK_ID, (
            f"UNK ID mismatch: expected {self.UNK_ID}, got {self.sp.unk_id()}"
        )
        assert self.sp.bos_id() == self.BOS_ID, (
            f"BOS ID mismatch: expected {self.BOS_ID}, got {self.sp.bos_id()}"
        )
        assert self.sp.eos_id() == self.EOS_ID, (
            f"EOS ID mismatch: expected {self.EOS_ID}, got {self.sp.eos_id()}"
        )

    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return self.sp.get_piece_size()

    @property
    def pad_id(self) -> int:
        return self.PAD_ID

    @property
    def unk_id(self) -> int:
        return self.UNK_ID

    @property
    def bos_id(self) -> int:
        return self.BOS_ID

    @property
    def eos_id(self) -> int:
        return self.EOS_ID

    def encode(
        self,
        text: str,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[int]:
        """
        Encode text to token IDs.

        Args:
            text: Input text
            add_bos: Add BOS token at the beginning
            add_eos: Add EOS token at the end

        Returns:
            List of token IDs
        """
        ids = self.sp.encode_as_ids(text)

        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]

        return ids

    def decode(
        self,
        ids: List[int],
        skip_special_tokens: bool = True,
    ) -> str:
        """
        Decode token IDs to text.

        Args:
            ids: List of token IDs
            skip_special_tokens: Remove special tokens from output

        Returns:
            Decoded text
        """
        if skip_special_tokens:
            ids = [
                id for id in ids if id not in [self.PAD_ID, self.BOS_ID, self.EOS_ID]
            ]

        return self.sp.decode(ids)

    def encode_batch(
        self,
        texts: List[str],
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> List[List[int]]:
        """Encode multiple texts."""
        return [self.encode(text, add_bos, add_eos) for text in texts]

    def decode_batch(
        self,
        ids_batch: List[List[int]],
        skip_special_tokens: bool = True,
    ) -> List[str]:
        """Decode multiple sequences."""
        return [self.decode(ids, skip_special_tokens) for ids in ids_batch]

    def tokenize(self, text: str) -> List[str]:
        """Get text as subword pieces."""
        return self.sp.encode_as_pieces(text)

    def id_to_piece(self, id: int) -> str:
        """Convert token ID to subword piece."""
        return self.sp.id_to_piece(id)

    def piece_to_id(self, piece: str) -> int:
        """Convert subword piece to token ID."""
        return self.sp.piece_to_id(piece)


def train_spm(
    input_files: Union[str, List[str]],
    model_prefix: str,
    vocab_size: int = 8000,
    model_type: str = "unigram",
    character_coverage: float = 1.0,
    output_dir: str = "models",
):
    """
    Train a SentencePiece model.

    Args:
        input_files: Input text file(s) for training
        model_prefix: Prefix for output model files
        vocab_size: Target vocabulary size
        model_type: Model type (unigram, bpe, char, word)
        character_coverage: Character coverage for training
        output_dir: Directory to save model files
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    # Handle input files
    if isinstance(input_files, list):
        input_path = ",".join(input_files)
    else:
        input_path = input_files

    # Full model path
    model_path = os.path.join(output_dir, model_prefix)

    # Build training command
    command = (
        f"--input={input_path} "
        f"--model_prefix={model_path} "
        f"--vocab_size={vocab_size} "
        f"--model_type={model_type} "
        f"--character_coverage={character_coverage} "
        f"--pad_id=0 --unk_id=1 --bos_id=2 --eos_id=3"
    )

    print("Training SentencePiece model...")
    print(f"Command: {command}")

    spm.SentencePieceTrainer.train(command)

    print(f"Model saved to {model_path}.model")
    print(f"Vocab saved to {model_path}.vocab")

    return f"{model_path}.model"
