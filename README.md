# MT System V2 - English to Vietnamese Machine Translation

A state-of-the-art Transformer-based machine translation system specifically optimized for English to Vietnamese translation. This project implements modern architectural improvements and features an experimental "Hope" architecture based on associative memory.

## 🌟 Key Features

- **Modern Transformer Architecture**:
  - **RoPE (Rotary Position Encoding)**: Improved position awareness.
  - **SwiGLU Activation**: Using SiLU for better gradient flow and performance.
  - **RMSNorm**: Faster and more stable normalization.
  - **Weight Tying**: Shared embeddings between encoder, decoder, and output projection.
- **Experimental "Hope" Architecture**:
  - **Associative Memory**: Matrix-valued memory for long-range dependencies.
  - **CMS (Continuum Memory System)**: Multi-scale temporal processing.
  - **M3 Optimizer**: Multi-scale Momentum Muon optimizer.
- **Robust Evaluation**:
  - **BLEU Score**: Standard metric via `sacrebleu`.
  - **Gemini Score**: LLM-as-judge evaluation for semantic accuracy and fluency.
  - **Beam Search**: Advanced decoding for higher quality translations.
- **Interactive Demo**: Built-in Gradio web interface for real-time testing.

## 🛠️ Installation

```bash
# Clone the repository
git clone <repository-url>
cd mt-system-v2

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Usage

### 1. Tokenizer Training
Before training the model, you need to train the SentencePiece tokenizer:
```bash
python -m src.data.tokenizer
```

### 2. Training
Train the model using the provided configuration:
```bash
python -m src.train --config configs/train_config.yaml
```
To resume training from a checkpoint:
```bash
python -m src.train --config configs/train_config.yaml --resume checkpoints/checkpoint_epoch_5.pth
```

### 3. Evaluation
Evaluate the model on the test set and compute BLEU/Gemini scores:
```bash
python -m src.evaluate --checkpoint checkpoints/best_model.pth --compute_gemini
```

### 4. Interactive Demo
Launch the Gradio web interface:
```bash
python src/demo.py --checkpoint checkpoints/best_model.pth
```

## ⚙️ Configuration

The system is controlled via `configs/train_config.yaml`. Key parameters include:
- `model`: Vocabulary size, dimensions, number of layers, etc.
- `training`: Batch size, learning rate, epochs, and warmup steps.
- `data`: Tokenizer path and dataset settings (supports PhoMT and OPUS-100).

## 📊 Project Structure

- `src/model/`: Transformer and Hope architecture implementations.
- `src/data/`: Tokenization and dataset loading logic.
- `src/trainer.py`: Core training loop and checkpoint management.
- `src/evaluate.py`: Evaluation metrics and beam search decoding.
- `src/demo.py`: Gradio web interface.

## 📝 License

This project is for research and educational purposes.
