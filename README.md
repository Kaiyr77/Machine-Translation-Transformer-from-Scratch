# English-to-Spanish Transformer from Scratch 🇪🇸

This repository contains a complete implementation of the **Transformer** architecture (from the paper *"Attention Is All You Need"*), built entirely from scratch using **PyTorch**.

The model is trained on the English-Spanish Anki/Tatoeba dataset to perform machine translation.

## 🚀 Features

*   **No HuggingFace:** Every component (Self-Attention, Cross-Attention, Encoder/Decoder Blocks) is implemented manually in `torch.nn`.
*   **Modern Optimizations:** Uses `torch.compile`, `Flash Attention` (`F.scaled_dot_product_attention`), and Mixed Precision (`AMP`) for efficient training.
*   **Custom Tokenizer:** Simple character/word-level tokenizer built from the dataset.
*   **Advanced Decoding:** Implements **Beam Search** for higher-quality translation inference compared to greedy decoding.

## 📊 Results

The model was trained for 10 epochs. 

| Metric | Result |
| :--- | :--- |
| **Final Training Loss** | 0.3521 |
| **Final Validation Loss** | 0.9994 |
| **BLEU Score (Greedy)** | 14.67 |
| **BLEU Score (Beam Search)** | **15.21** |

## Analysis
*   **Learning:** The model successfully converged, dropping training loss from ~5.0 to 0.35.
*   **Overfitting:** The gap between Training Loss (0.35) and Validation Loss (0.99) indicates the model began to overfit the training data around epoch 5-6. Future improvements would include increasing Dropout (currently 0.2) or applying Weight Decay.
*   **Beam Search:** Using Beam Search (width=3) yielded a higher BLEU score (15.21) compared to Greedy Decoding (14.67), confirming that the search algorithm successfully finds higher probability sequences.

## 🛠️ Model Architecture

The implementation follows the standard Encoder-Decoder structure:
1.  **Embedding:** Token + Learned Positional Embeddings.
2.  **Encoder:** Stack of layers with Multi-Head Self-Attention + MLP.
3.  **Decoder:** Stack of layers with Masked Self-Attention + Cross-Attention + MLP.
4.  **Pre-LN:** Layer Normalization is applied *before* the sub-layers for training stability.

## 💻 How to Run

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/kaiyr77/Machine-Translation-Transformer-from-Scratch.git
    ```
2.  **Open the Notebook:**
    You can run the `.ipynb` file locally or on Google Colab/Kaggle.
    
    *Note: The notebook expects the Anki English-Spanish dataset (spa.txt). If running on Kaggle, add the `engesp` dataset. If running locally, download `spa.txt` from [Tatoeba](https://www.manythings.org/anki/).*

## 📝 Example Translations

**Source:** "this is the strongest dog that i have ever seen ."
*   **Target:** "este es el perro más fuerte que jamás haya visto ."
*   **Model Prediction:** "este es el perro que no tengo que nunca ."

## 📚 References
*   Vaswani, A., et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
