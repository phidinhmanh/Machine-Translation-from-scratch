"""
Trainer Class for MT System V2

Provides a complete training loop with:
- LR Warmup with cosine decay
- Label smoothing loss
- Gradient clipping
- Mixed precision training (AMP)
- Checkpointing and resumption
- Logging and metrics
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import GradScaler, autocast
import os
import math
from tqdm import tqdm

from config import TrainArgConfig
from model import Transformer


class LabelSmoothingLoss(nn.Module):
    """
    Cross Entropy Loss with Label Smoothing.

    Smooths the target distribution to prevent overconfidence.
    """

    def __init__(
        self,
        vocab_size: int,
        padding_idx: int = 0,
        smoothing: float = 0.1,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.padding_idx = padding_idx
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute label smoothing loss.

        Args:
            logits: Model logits [batch * seq_len, vocab_size]
            target: Target labels [batch * seq_len]

        Returns:
            Scalar loss
        """
        # Standard cross entropy
        log_probs = torch.log_softmax(logits, dim=-1)

        # Create smooth distribution
        smooth_target = torch.zeros_like(log_probs)
        smooth_target.fill_(
            self.smoothing / (self.vocab_size - 2)
        )  # -2 for PAD and true label
        smooth_target.scatter_(1, target.unsqueeze(1), self.confidence)
        smooth_target[:, self.padding_idx] = 0

        # Mask out padding positions
        pad_mask = target == self.padding_idx
        smooth_target[pad_mask] = 0

        # Compute loss
        loss = (-smooth_target * log_probs).sum(dim=-1)
        loss = loss.masked_fill(pad_mask, 0.0)

        # Average over non-padded tokens
        num_tokens = (~pad_mask).sum()
        return loss.sum() / num_tokens.clamp(min=1)


def get_cosine_schedule_with_warmup(
    optimizer: optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
):
    """
    Create learning rate scheduler with linear warmup and cosine decay.

    Args:
        optimizer: Optimizer to schedule
        warmup_steps: Number of warmup steps
        total_steps: Total number of training steps
        min_lr_ratio: Minimum LR as ratio of max LR

    Returns:
        LambdaLR scheduler
    """

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            # Linear warmup
            return step / max(1, warmup_steps)
        else:
            # Cosine decay
            progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
            return min_lr_ratio + (1 - min_lr_ratio) * 0.5 * (
                1 + math.cos(math.pi * progress)
            )

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


class Trainer:
    """
    Trainer class for machine translation.

    Handles the complete training loop including:
    - Forward/backward passes
    - Gradient clipping
    - Learning rate scheduling with warmup
    - Mixed precision training
    - Checkpointing
    - Logging
    """

    def __init__(
        self,
        model: Transformer,
        config: TrainArgConfig,
        train_loader,
        val_loader=None,
    ):
        """
        Args:
            model: Transformer model
            config: Training configuration
            train_loader: Training DataLoader
            val_loader: Validation DataLoader (optional)
        """
        self.model = model
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = config.device

        # Move model to device
        self.model = self.model.to(self.device)

        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config.training.learning_rate,
            weight_decay=config.training.weight_decay,
            betas=(0.9, 0.98),
            eps=1e-9,
        )

        # Loss function with label smoothing
        self.criterion = LabelSmoothingLoss(
            vocab_size=config.model.vocab_size,
            padding_idx=0,
            smoothing=config.training.label_smoothing,
        )

        # Learning rate scheduler
        total_steps = len(train_loader) * config.training.epochs
        self.scheduler = get_cosine_schedule_with_warmup(
            self.optimizer,
            warmup_steps=config.training.warmup_steps,
            total_steps=total_steps,
        )

        # Mixed precision scaler
        self.scaler = GradScaler(enabled=(config.device == "cuda"))

        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_val_loss = float("inf")

        # Create save directory
        os.makedirs(config.save_dir, exist_ok=True)

    def train_epoch(self, epoch: int) -> float:
        """
        Train for one epoch.

        Args:
            epoch: Current epoch number

        Returns:
            Average training loss
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0

        pbar = tqdm(self.train_loader, desc=f"Epoch {epoch}")

        for batch in pbar:
            # Get data
            src = batch["src_ids"].to(self.device)
            tgt = batch["tgt_ids"].to(self.device)

            # Teacher forcing: input is tgt[:-1], labels is tgt[1:]
            decoder_input = tgt[:, :-1]
            labels = tgt[:, 1:]

            # Forward pass with mixed precision
            self.optimizer.zero_grad()

            with autocast(enabled=(self.device == "cuda")):
                logits = self.model(src, decoder_input)
                loss = self.criterion(
                    logits.reshape(-1, logits.size(-1)),
                    labels.reshape(-1),
                )

            # Backward pass
            self.scaler.scale(loss).backward()

            # Gradient clipping
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                self.config.training.gradient_clip,
            )

            # Optimizer step
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()

            # Logging
            total_loss += loss.item()
            num_batches += 1
            self.global_step += 1

            # Update progress bar
            current_lr = self.scheduler.get_last_lr()[0]
            pbar.set_postfix(
                {
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{current_lr:.2e}",
                }
            )

        return total_loss / num_batches

    @torch.no_grad()
    def evaluate(self) -> float:
        """
        Evaluate on validation set.

        Returns:
            Average validation loss
        """
        if self.val_loader is None:
            return float("inf")

        self.model.eval()
        total_loss = 0.0
        num_batches = 0

        for batch in tqdm(self.val_loader, desc="Validating"):
            src = batch["src_ids"].to(self.device)
            tgt = batch["tgt_ids"].to(self.device)

            decoder_input = tgt[:, :-1]
            labels = tgt[:, 1:]

            logits = self.model(src, decoder_input)
            loss = self.criterion(
                logits.reshape(-1, logits.size(-1)),
                labels.reshape(-1),
            )

            total_loss += loss.item()
            num_batches += 1

        return total_loss / num_batches

    def save_checkpoint(self, filename: str, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            "epoch": self.current_epoch,
            "global_step": self.global_step,
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict(),
            "scaler_state_dict": self.scaler.state_dict(),
            "best_val_loss": self.best_val_loss,
            "config": self.config.to_dict(),
        }

        path = os.path.join(self.config.save_dir, filename)
        torch.save(checkpoint, path)
        print(f"💾 Saved checkpoint to {path}")

        if is_best:
            best_path = os.path.join(self.config.save_dir, "best_model.pth")
            torch.save(self.model.state_dict(), best_path)
            print(f"🏆 Saved best model to {best_path}")

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
        except Exception as e:
            from pathlib import Path

            # Try to find a checkpoint file in the directory
            checkpoint_files = list(Path(checkpoint_path).rglob("*.pth"))
            if not checkpoint_files:
                raise FileNotFoundError(
                    f"Checkpoint not found: {checkpoint_path}"
                ) from e
            checkpoint_path = str(checkpoint_files[0])
            checkpoint = torch.load(checkpoint_path, map_location=self.device)

        print(f"📂 Resuming from {checkpoint_path}")
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        self.scaler.load_state_dict(checkpoint["scaler_state_dict"])
        self.current_epoch = checkpoint["epoch"]
        self.global_step = checkpoint["global_step"]
        self.best_val_loss = checkpoint["best_val_loss"]

        print(f"   Resuming from epoch {self.current_epoch + 1}")

    def train(self):
        """Run full training loop."""
        print(f"🚀 Starting training for {self.config.training.epochs} epochs")
        print(f"   Device: {self.device}")
        print(
            f"   Model parameters: {sum(p.numel() for p in self.model.parameters()):,}"
        )

        for epoch in range(self.current_epoch + 1, self.config.training.epochs + 1):
            self.current_epoch = epoch

            # Train
            train_loss = self.train_epoch(epoch)

            # Validate
            val_loss = self.evaluate()

            # Log
            current_lr = self.scheduler.get_last_lr()[0]
            print(
                f"Epoch {epoch}: Train Loss = {train_loss:.4f}, Val Loss = {val_loss:.4f}, LR = {current_lr:.2e}"
            )

            # Save checkpoint
            is_best = val_loss < self.best_val_loss
            if is_best:
                self.best_val_loss = val_loss

            self.save_checkpoint(f"checkpoint_epoch_{epoch}.pth", is_best=is_best)

        print("🎉 Training completed!")
