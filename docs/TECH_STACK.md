# Tech stack

"Now" is in the repo today. The rest is added in the phase that needs it, not before.

| Area | Choice | From |
|---|---|---|
| Language and packages | Python 3.12 or newer, uv | Now |
| Models | PyTorch | Now |
| Checks | pytest, ruff, pyright, lefthook, GitHub Actions | Phase 1 |
| Pretrained models | Hugging Face Transformers and Datasets | Phase 4 |
| LoRA on a pretrained model | PEFT | Phase 4 |
| 8-bit and 4-bit weights | bitsandbytes, on an NVIDIA GPU | Phase 4 |
| Reference model for comparisons | Gemini API through Google AI Studio | Phase 4 |
| Classifier baseline | scikit-learn | Phase 5 |
| Demo | Streamlit | Phase 7 |
| Service | FastAPI, Docker | Phase 10 |
| Preference tuning | DPO with Hugging Face TRL | Phase 11 |

## Where things run

- **MacBook (M2 Pro, 16 GB):** TadeuszGPT, tests, the scikit-learn baseline and the demo
- **Google Colab with a GPU:** training and quantizing the pretrained model, and fine-tuning the classifier

Colab notebooks import the code from this repo. They don't hold a second copy of it.

## Choosing the pretrained models

The three candidates are in Phase 4 of `docs/PLAN.md`. Check them again at the start of that phase, because the options change quickly. Each must:

1. handle Polish well, checked on ten prompts
2. have a license that allows fine-tuning and a public demo
3. be small enough to train with LoRA on a Colab GPU, about 0.5B to 5B parameters, in 4-bit if needed

Record any change and the reason in `docs/PLAN.md`.

## Files

- Weights over 10 MB don't go into git. Publish them on the Hugging Face Hub if Michał asks.
- Keys and tokens go in `.env`, which git ignores.
