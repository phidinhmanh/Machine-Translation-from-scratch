"""
Main Training Script for MT System V2

Usage:
    python -m src.train --config configs/train_config.yaml
    python -m src.train --config configs/train_config.yaml --resume checkpoints/checkpoint_epoch_5.pth
"""

import argparse
import os
import torch
from datasets import load_dataset

from config import TrainArgConfig
from model import Transformer
from data.tokenizer import SPMTokenizer
from data.dataset import get_dataloader, load_phomt
from trainer import Trainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train MT Transformer Model")

    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of epochs",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="Override batch size",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device (cuda/cpu)",
    )

    return parser.parse_args()


def main():
    """Main training entry point."""
    args = parse_args()

    # Load configuration
    print(f"📁 Loading config from {args.config}")
    config = TrainArgConfig.from_yaml(args.config)

    # Override with command line args
    if args.epochs:
        config.training.epochs = args.epochs
    if args.batch_size:
        config.training.batch_size = args.batch_size
    if args.device:
        config.device = args.device

    print(f"\n{config}\n")

    # Check device
    if config.device == "cuda" and not torch.cuda.is_available():
        print("⚠️ CUDA not available, falling back to CPU")
        config.device = "cpu"

    # Load tokenizer
    print(f"📚 Loading tokenizer from {config.data.spm_model}")
    if not os.path.exists(config.data.spm_model):
        raise FileNotFoundError(
            f"Tokenizer model not found: {config.data.spm_model}\n"
            "Please train SPM first using: python -m src.data.tokenizer"
        )
    tokenizer = SPMTokenizer(config.data.spm_model)
    print(f"   Vocab size: {tokenizer.vocab_size}")

    # Load datasets
    print("📦 Loading datasets...")
    if config.data.local_data:
        print("   Using local PhoMT dataset")
        datasets = load_phomt(config.data.phomt_dir)
        train_data = datasets["train"]
        val_data = datasets.get("validation", None)
    else:
        print("   Using OPUS-100 en-vi dataset")
        datasets = load_dataset("opus100", "en-vi")
        train_data = datasets["train"]
        val_data = datasets["validation"]

    # Create data loaders
    print("🔄 Creating data loaders...")
    train_loader = get_dataloader(
        train_data,
        tokenizer=tokenizer,
        batch_size=config.training.batch_size,
        max_len=config.data.max_len,
        shuffle=True,
        split=None,  # Already selected split
    )

    val_loader = None
    if val_data:
        val_loader = get_dataloader(
            val_data,
            tokenizer=tokenizer,
            batch_size=config.training.batch_size,
            max_len=config.data.max_len,
            shuffle=False,
            split=None,
        )

    print(f"   Train batches: {len(train_loader)}")
    if val_loader:
        print(f"   Val batches: {len(val_loader)}")

    # Create model
    print("🏗️ Initializing model...")
    model = Transformer(
        vocab_size=config.model.vocab_size,
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        ff_expansion=config.model.ff_expansion,
        dropout=config.model.dropout,
        max_len=config.model.max_len,
        pad_idx=tokenizer.pad_id,
    )

    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   Trainable parameters: {num_params:,}")

    # Create trainer
    trainer = Trainer(
        model=model,
        config=config,
        train_loader=train_loader,
        val_loader=val_loader,
    )

    # Resume if specified
    if args.resume:
        print(f"📂 Resuming from {args.resume}")
        trainer.load_checkpoint(args.resume)

    # Train
    trainer.train()

    print("\n✅ Training complete!")
    print(f"   Best model saved to: {config.save_dir}/best_model.pth")


if __name__ == "__main__":
    main()
