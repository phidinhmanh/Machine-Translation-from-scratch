"""
Evaluation Script for MT System V2

Features:
- BLEU score computation using sacrebleu
- Gemini score (LLM-as-judge) evaluation
- Beam search decoding
- Sample translations visualization
"""

import torch
import argparse
import os
import sacrebleu
import matplotlib.pyplot as plt
from tqdm import tqdm
from typing import List, Optional
from data.dataset import load_phomt
from config import TrainArgConfig
from model import Transformer
from data.tokenizer import SPMTokenizer


def beam_search_decode(
    model: Transformer,
    src: torch.Tensor,
    tokenizer: SPMTokenizer,
    device: str,
    beam_size: int = 5,
    max_len: int = 128,
    length_penalty: float = 0.6,
) -> List[int]:
    """
    Beam search decoding for translation.

    Args:
        model: Trained Transformer model
        src: Source tensor [1, src_len]
        tokenizer: SPMTokenizer instance
        device: Device to use
        beam_size: Number of beams
        max_len: Maximum generation length
        length_penalty: Length normalization penalty

    Returns:
        List of generated token IDs
    """
    model.eval()

    bos_id = tokenizer.bos_id
    eos_id = tokenizer.eos_id

    with torch.no_grad():
        # Encode source once
        src_mask = model.make_src_mask(src)
        encoder_output = model.encode(src, src_mask)

        # Initialize beams: (sequence, score)
        beams = [(torch.tensor([bos_id], dtype=torch.long, device=device), 0.0)]
        completed = []

        for step in range(max_len):
            all_candidates = []

            for seq, score in beams:
                # Check if completed
                if seq[-1].item() == eos_id:
                    # Apply length penalty
                    normalized_score = score / (len(seq) ** length_penalty)
                    completed.append((seq, normalized_score))
                    continue

                # Decode
                tgt_input = seq.unsqueeze(0)
                tgt_mask = model.make_tgt_mask(tgt_input)

                decoder_output = model.decode(
                    tgt_input, encoder_output, tgt_mask, src_mask
                )
                logits = model.output_proj(decoder_output[:, -1:])
                log_probs = torch.log_softmax(logits, dim=-1).squeeze()

                # Get top-k tokens
                topk_probs, topk_ids = torch.topk(log_probs, beam_size)

                for i in range(beam_size):
                    token_id = topk_ids[i]
                    token_prob = topk_probs[i].item()

                    new_seq = torch.cat([seq, token_id.unsqueeze(0)])
                    new_score = score + token_prob

                    all_candidates.append((new_seq, new_score))

            # Keep top beams
            if not all_candidates:
                break

            all_candidates.sort(key=lambda x: x[1], reverse=True)
            beams = all_candidates[:beam_size]

            # Early stop if all beams completed
            if len(completed) >= beam_size:
                break

        # Add remaining beams to completed
        for seq, score in beams:
            normalized_score = score / (len(seq) ** length_penalty)
            completed.append((seq, normalized_score))

        # Return best sequence
        if completed:
            completed.sort(key=lambda x: x[1], reverse=True)
            return completed[0][0].cpu().tolist()
        else:
            return [bos_id, eos_id]


def compute_bleu(
    references: List[str],
    candidates: List[str],
) -> float:
    """
    Compute corpus BLEU score using sacrebleu.

    Args:
        references: List of reference translations
        candidates: List of candidate translations

    Returns:
        BLEU score
    """
    bleu = sacrebleu.corpus_bleu(candidates, [references])
    return bleu.score


def get_gemini_score(
    source: str,
    reference: str,
    candidate: str,
    api_key: Optional[str] = None,
) -> Optional[int]:
    """
    Get translation quality score from Gemini LLM.

    Args:
        source: Source text
        reference: Reference translation
        candidate: Model's translation
        api_key: Gemini API key (uses env var if not provided)

    Returns:
        Score 0-100 or None if failed
    """
    api_key = api_key or os.getenv("GEMINI_API_KEY")

    if not api_key:
        print('can not connect with gemini API')
        return None

    try:
        import google.generativeai as genai

        genai.configure(api_key=api_key) # type: ignore
        model = genai.GenerativeModel("models/gemini-2.0-flash") # type: ignore

        prompt = f"""You are a professional translator. Evaluate the quality of the translation from English to Vietnamese.

Source (English): "{source}"
Reference (Vietnamese): "{reference}"
Candidate (Machine Translation): "{candidate}"

Score the Candidate translation on a scale from 0 to 100 based on:
- Accuracy: Does it convey the same meaning?
- Fluency: Does it read naturally?
- Completeness: Are all parts translated?

Return ONLY a single integer number (0-100), nothing else."""

        response = model.generate_content(prompt)
        score = int(response.text.strip())
        return max(0, min(100, score))

    except Exception as e:
        print(f"Gemini scoring failed: {e}")
        return None


class Evaluator:
    """
    Evaluator class for translation quality assessment.
    """

    def __init__(
        self,
        model: Transformer,
        tokenizer: SPMTokenizer,
        device: str = "cuda",
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.model.to(device)
        self.model.eval()

    def translate(
        self,
        text: str,
        beam_size: int = 5,
        max_len: int = 128,
    ) -> str:
        """Translate a single text."""
        # Tokenize
        src_ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)

        # Decode
        pred_ids = beam_search_decode(
            self.model,
            src_tensor,
            self.tokenizer,
            self.device,
            beam_size=beam_size,
            max_len=max_len,
        )

        # Decode to text
        return self.tokenizer.decode(pred_ids, skip_special_tokens=True)

    def evaluate_dataset(
        self,
        dataset,
        beam_size: int = 5,
        max_samples: Optional[int] = None,
        compute_gemini: bool = False,
        gemini_samples: int = 50,
    ) -> dict:
        """
        Evaluate on a dataset.

        Args:
            dataset: Dataset with translation pairs
            beam_size: Beam size for decoding
            max_samples: Maximum samples to evaluate
            compute_gemini: Whether to compute Gemini scores
            gemini_samples: Number of samples for Gemini scoring

        Returns:
            Dictionary with evaluation metrics
        """
        sources = []
        references = []
        candidates = []
        gemini_scores = []

        # Limit samples if specified
        if max_samples:
            dataset = list(dataset)[:max_samples]

        print(f"🔍 Evaluating {len(dataset)} samples...")

        for item in tqdm(dataset):
            # Handle different dataset formats
            if "translation" in item:
                src_text = item["translation"]["en"]
                ref_text = item["translation"]["vi"]
            else:
                src_text = item["en"]
                ref_text = item["vi"]

            # Translate
            pred_text = self.translate(src_text, beam_size=beam_size)

            sources.append(src_text)
            references.append(ref_text)
            candidates.append(pred_text)

            # Gemini scoring for subset
            if compute_gemini and len(gemini_scores) < gemini_samples:
                score = get_gemini_score(src_text, ref_text, pred_text)
                if score is not None:
                    gemini_scores.append(score)

        # Compute BLEU
        bleu = compute_bleu(references, candidates)

        results = {
            "bleu": bleu,
            "num_samples": len(candidates),
            "sources": sources,
            "references": references,
            "candidates": candidates,
        }

        if gemini_scores:
            results["gemini_avg"] = sum(gemini_scores) / len(gemini_scores)
            results["gemini_scores"] = gemini_scores

        return results

    def print_samples(self, results: dict, num_samples: int = 50):
        """Print sample translations."""
        print("\n" + "=" * 60)
        print("SAMPLE TRANSLATIONS")
        print("=" * 60)

        for i in range(min(num_samples, len(results["sources"]))):
            print(f"\n[{i + 1}]")
            print(f"SRC: {results['sources'][i]}")
            print(f"REF: {results['references'][i]}")
            print(f"PRED: {results['candidates'][i]}")
            print("-" * 40)

    def plot_bleu_by_length(
        self, results: dict, save_path: str = "results/bleu_analysis.png"
    ):
        """Plot BLEU score by sentence length."""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)

        # Group by length
        refs = results["references"]
        cands = results["candidates"]

        bins = {}
        for i, ref in enumerate(refs):
            length = len(ref.split())
            bin_idx = (length // 10) * 10
            if bin_idx not in bins:
                bins[bin_idx] = {"refs": [], "cands": []}
            bins[bin_idx]["refs"].append(ref)
            bins[bin_idx]["cands"].append(cands[i])

        # Compute BLEU per bin
        sorted_bins = sorted(bins.keys())
        bleu_scores = []

        for b in sorted_bins:
            if bins[b]["refs"]:
                score = sacrebleu.corpus_bleu(bins[b]["cands"], [bins[b]["refs"]]).score
                bleu_scores.append(score)
            else:
                bleu_scores.append(0)

        # Plot
        plt.figure(figsize=(10, 5))
        plt.bar(
            [f"{b}-{b + 10}" for b in sorted_bins],
            bleu_scores,
            color="steelblue",
            edgecolor="black",
        )
        plt.xlabel("Sentence Length (words)")
        plt.ylabel("BLEU Score")
        plt.title("Translation Quality vs Sentence Length")
        plt.grid(axis="y", linestyle="--", alpha=0.7)
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()

        print(f"📊 Saved plot to {save_path}")


def main():
    """Main evaluation script."""
    parser = argparse.ArgumentParser(description="Evaluate MT Model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Model checkpoint path",
    )
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml", help="Config file"
    )
    parser.add_argument(
        "--spm_model", type=str, default="models/spm.model", help="SPM model path"
    )
    parser.add_argument("--beam_size", type=int, default=8, help="Beam size")
    parser.add_argument(
        "--max_samples", type=int, default=100, help="Max evaluation samples"
    )
    parser.add_argument(
        "--compute_gemini", action="store_true", help="Compute Gemini scores"
    )
    parser.add_argument(
        "--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    # Load config
    config = TrainArgConfig.from_yaml(args.config)

    # Load tokenizer
    tokenizer = SPMTokenizer(args.spm_model)

    # Load model
    print(f"🏗️ Loading model from {args.checkpoint}")
    model = Transformer(
        vocab_size=config.model.vocab_size,
        embed_dim=config.model.embed_dim,
        num_heads=config.model.num_heads,
        num_layers=config.model.num_layers,
        ff_expansion=config.model.ff_expansion,
        dropout=0.0,  # No dropout for eval
        max_len=config.model.max_len,
    )
    model.load_state_dict(torch.load(args.checkpoint, map_location=args.device))

    # Create evaluator
    evaluator = Evaluator(model, tokenizer, args.device)

    # Load test data
    test_data = load_phomt(config.data.phomt_dir, detokenization=True)["test"]


    # Evaluate
    results = evaluator.evaluate_dataset(
        test_data,
        beam_size=args.beam_size,
        max_samples=args.max_samples,
    )

    # Print results
    print(f"\n{'=' * 60}")
    print("EVALUATION RESULTS")
    print(f"{'=' * 60}")
    print(f"✅ BLEU Score: {results['bleu']:.2f}")
    if "gemini_avg" in results:
        print(f"🤖 Gemini Score: {results['gemini_avg']:.2f}/100")

    # Print samples
    evaluator.print_samples(results)

    # Plot analysis
    evaluator.plot_bleu_by_length(results)


if __name__ == "__main__":
    main()
