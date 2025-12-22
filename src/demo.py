"""
Gradio Demo for MT System V2

Provides a web interface for testing the translation model.

Usage:
    python src/demo.py --checkpoint checkpoints/best_model.pth
"""

import argparse
import torch
import gradio as gr

from config import TrainArgConfig
from model import Transformer
from data.tokenizer import SPMTokenizer
from evaluate import beam_search_decode


class TranslationDemo:
    """Translation demo with Gradio interface."""

    def __init__(
        self,
        checkpoint_path: str,
        config_path: str = "configs/train_config.yaml",
        spm_model_path: str = "models/spm.model",
        device: str = None, # pyright: ignore[reportArgumentType]
    ):
        """
        Initialize the translation demo.

        Args:
            checkpoint_path: Path to model checkpoint
            config_path: Path to config YAML
            spm_model_path: Path to SPM model
            device: Device to use (auto-detect if None)
        """
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        # Load config
        print(f"📁 Loading config from {config_path}")
        self.config = TrainArgConfig.from_yaml(config_path)

        # Load tokenizer
        print(f"📚 Loading tokenizer from {spm_model_path}")
        self.tokenizer = SPMTokenizer(spm_model_path)

        # Load model
        print(f"🏗️ Loading model from {checkpoint_path}")
        self.model = Transformer(
            vocab_size=self.config.model.vocab_size,
            embed_dim=self.config.model.embed_dim,
            num_heads=self.config.model.num_heads,
            num_layers=self.config.model.num_layers,
            ff_expansion=self.config.model.ff_expansion,
            dropout=0.0,  # No dropout for inference
            max_len=self.config.model.max_len,
        )

        state_dict = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(state_dict)
        self.model.to(self.device)
        self.model.eval()

        print(f"✅ Model loaded on {self.device}")

    def translate(
        self,
        text: str,
        beam_size: int = 5,
        max_len: int = 128,
    ) -> str:
        """
        Translate text from English to Vietnamese.

        Args:
            text: Input English text
            beam_size: Beam size for decoding
            max_len: Maximum output length

        Returns:
            Translated Vietnamese text
        """
        if not text.strip():
            return ""

        # Normalize to lowercase (model was trained on lowercase data)
        text = text.lower()

        # Tokenize input
        src_ids = self.tokenizer.encode(text, add_bos=True, add_eos=True)
        src_tensor = torch.tensor([src_ids], dtype=torch.long, device=self.device)

        # Generate translation
        pred_ids = beam_search_decode(
            self.model,
            src_tensor,
            self.tokenizer,
            self.device,
            beam_size=beam_size,
            max_len=max_len,
        )

        # Decode output
        translation = self.tokenizer.decode(pred_ids, skip_special_tokens=True)
        return translation

    def translate_with_details(
        self,
        text: str,
        beam_size: int = 5,
        max_len: int = 128,
    ) -> tuple:
        """
        Translate with additional details.

        Returns:
            Tuple of (translation, tokens, token_count)
        """
        if not text.strip():
            return "", "", 0

        # Debug logging
        beam_size = int(beam_size)
        max_len = int(max_len)
        print(
            f"🔄 Translation request: '{text[:50]}...' beam={beam_size} max_len={max_len}"
        )

        try:
            translation = self.translate(text, beam_size, max_len)
            print(f"✅ Result: '{translation[:50]}...'")

            # Get token details
            src_tokens = self.tokenizer.tokenize(text)
            tgt_tokens = self.tokenizer.tokenize(translation)

            src_token_str = " | ".join(src_tokens)
            tgt_token_str = " | ".join(tgt_tokens)

            return (
                translation,
                f"Source: {src_token_str}\nTarget: {tgt_token_str}",
                len(tgt_tokens),
            )
        except Exception as e:
            error_msg = f"❌ Translation error: {str(e)}"
            print(error_msg)
            import traceback

            traceback.print_exc()
            return error_msg, f"Error: {str(e)}", 0


def create_gradio_interface(demo: TranslationDemo):
    """Create Gradio interface for the translation demo."""

    # Custom CSS for better styling
    custom_css = """
    .gradio-container {
        font-family: 'Inter', sans-serif;
    }
    .output-text {
        font-size: 1.2em;
        line-height: 1.6;
    }
    """

    with gr.Blocks(
        css=custom_css, title="MT System V2 - Translation Demo"
    ) as interface:
        gr.Markdown("""
        # 🌏 MT System V2 - English to Vietnamese Translation
        
        A Transformer-based machine translation system with:
        - **RoPE** (Rotary Position Encoding)
        - **SwiGLU** activation with SiLU
        - **Beam Search** decoding
        """)

        with gr.Row():
            with gr.Column(scale=1):
                input_text = gr.Textbox(
                    label="English Text",
                    placeholder="Enter English text to translate...",
                    lines=4,
                    max_lines=10,
                )

                with gr.Row():
                    beam_size = gr.Slider(
                        minimum=1,
                        maximum=10,
                        value=5,
                        step=1,
                        label="Beam Size",
                    )
                    max_len = gr.Slider(
                        minimum=32,
                        maximum=256,
                        value=128,
                        step=16,
                        label="Max Length",
                    )

                translate_btn = gr.Button("🔄 Translate", variant="primary")

            with gr.Column(scale=1):
                output_text = gr.Textbox(
                    label="Vietnamese Translation",
                    lines=4,
                    max_lines=10,
                    interactive=False,
                )

                with gr.Accordion("Token Details", open=False):
                    token_details = gr.Textbox(
                        label="Tokenization",
                        lines=3,
                        interactive=False,
                    )
                    token_count = gr.Number(
                        label="Output Tokens",
                        interactive=False,
                    )

        # Example inputs
        gr.Examples(
            examples=[
                ["Hello, how are you today?"],
                ["The weather is beautiful this morning."],
                ["Machine learning is transforming the world."],
                ["I love learning new languages."],
                ["Thank you for your help."],
            ],
            inputs=input_text,
            label="Example Sentences",
        )

        # Event handlers
        translate_btn.click(
            fn=demo.translate_with_details,
            inputs=[input_text, beam_size, max_len],
            outputs=[output_text, token_details, token_count],
        )

        # Also translate on Enter key
        input_text.submit(
            fn=demo.translate_with_details,
            inputs=[input_text, beam_size, max_len],
            outputs=[output_text, token_details, token_count],
        )

    return interface


def main():
    """Main entry point for the Gradio demo."""
    parser = argparse.ArgumentParser(description="MT Translation Demo")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="checkpoints/best_model.pth",
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/train_config.yaml",
        help="Path to config file",
    )
    parser.add_argument(
        "--spm_model",
        type=str,
        default="models/spm.model",
        help="Path to SPM model",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use (auto-detect if not specified)",
    )
    parser.add_argument(
        "--share",
        action="store_true",
        default=False,
        help="Create a public shareable link",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=7860,
        help="Port to run the server on",
    )

    args = parser.parse_args()

    # Create demo
    demo = TranslationDemo(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        spm_model_path=args.spm_model,
        device=args.device,
    )

    # Create and launch Gradio interface
    interface = create_gradio_interface(demo)

    print(f"\n🚀 Starting Gradio server on port {args.port}...")
    interface.launch(
        server_port=args.port,
        share=args.share,
        show_error=True,
    )


if __name__ == "__main__":
    main()
