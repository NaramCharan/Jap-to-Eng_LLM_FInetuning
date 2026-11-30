# ⚖️ Japanese → English Legal Translation: LoRA Fine-Tuning

**`LLM Fine-Tuning · LoRA · Machine Translation · Hugging Face`**

I fine-tuned **[PLaMo 3 Translate 0.8B](https://huggingface.co/pfnet/plamo-3-translate-0.8b)** (Preferred Networks,
Nov 2026) on Japanese legal text with LoRA. The training data is a parallel corpus of Japanese statutes and their
English translations. I built this as a starter project while working through the Hugging Face LLM course. It is a
first step towards a larger fine-tuning project, and it was done entirely on a MacBook.

> 🚧 **Work in progress.** Training runs end to end. Inference and BLEU evaluation are not complete yet, so no
> quality numbers are claimed.

| | |
|---|---|
| **Model** | `pfnet/plamo-3-translate-0.8b` (~0.89B params) |
| **Data** | [`nntsuzu/Japanese-Law-Translation`](https://huggingface.co/datasets/nntsuzu/Japanese-Law-Translation) |
| **Method** | LoRA (`r=4`, `alpha=8`, all linear layers), **0.26% of params trainable** |
| **Run** | 500 train / 50 val examples · 3 epochs · 1,500 steps · ~11 min on Apple MPS |

---

## 🧠 How It Works

A decoder-only model has no separate source and target. Each example is a single sequence: the chat-template
prompt holding the Japanese sentence, then the English translation. **The prompt is masked with `-100`**, so the
loss is computed only on the translation.

```python
prompt_ids = tokenizer.apply_chat_template(
    [{'role': 'user', 'content': ja}], source_lang='ja', target_lang='en',
    add_generation_prompt=True, return_dict=True)['input_ids']

target_ids = tokenizer(en, add_special_tokens=False)['input_ids'] + [tokenizer.eos_token_id]

input_ids = prompt_ids + target_ids
labels    = [-100] * len(prompt_ids) + target_ids   # learn the translation, not the input
```

- **Uses the model's own chat template**, so fine-tuning starts from the prompt format PLaMo was trained on.
- **Puts EOS in the labels**, so the model learns where a translation ends.
- **Applies LoRA to all linear layers**, which trains 2.29M of 892.6M parameters.

---

## 📊 Status

| Step | Status |
|---|---|
| Preprocessing, prompt masking, LoRA, training | ✅ Done (average train loss 4.67) |
| Inference | ❌ `TemplateError`: the dataset was passed to `apply_chat_template` instead of chat messages |
| SacreBLEU: base model vs fine-tuned | ⏳ Next |

**Known issues to fix in the next run:**
- The learning rate `1e-6` is too low for LoRA. It needs to be swept towards `1e-4`.
- The train/val split has no fixed seed.
- Truncating to 256 tokens can cut off EOS on long statutes.

---

## ⚡ Usage

```bash
git clone https://github.com/NaramCharan/Jap-to-Eng_LLM_FInetuning.git
cd Jap-to-Eng_LLM_FInetuning
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook Translation.ipynb
```

The model and dataset download from the Hugging Face Hub on first run. PLaMo needs `trust_remote_code=True`.

---

## 🔮 Next Steps

- [ ] Fix inference, then compare BLEU for the **base model and the fine-tuned model** on the same validation set
- [ ] Sweep the learning rate, seed the split, filter by length instead of truncating
- [ ] Train on the full corpus on a GPU (Kaggle / Colab)
- [ ] Add COMET and a side-by-side examples table (source · base · fine-tuned · reference)

---

## ⚠️ Notes

- **This is a pipeline proof, not a converged model.** Training used 500 examples.
- **BLEU can't check legal meaning.** A dropped "unless" barely moves the score.
- **Licensing.** PLaMo 3 Translate is under the PLaMo Community License. The dataset is based on the Ministry of
  Justice's Japanese Law Translation database.

**Built on:** the Hugging Face LLM Course, and Andrej Karpathy's from-scratch transformer and tokenizer series.

---

**Naram Charan** · [LinkedIn](https://www.linkedin.com/in/naramcharan/) · [Email](mailto:charannaram1710@gmail.com)
