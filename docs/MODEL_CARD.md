---
base_model: speakleash/Bielik-4.5B-v3
library_name: peft
pipeline_tag: text-generation
license: apache-2.0
language:
- pl
tags:
- lora
- poetry
---

# Bielik 4.5B, Beniowski LoRA

A LoRA adapter that makes [Bielik 4.5B v3](https://huggingface.co/speakleash/Bielik-4.5B-v3) continue a Polish text in verse, in the style of Juliusz Słowacki's *Beniowski*. A learning project: the code, the measurements and the comparison with other models are in [tadeusz-gpt](https://github.com/michallitwin/tadeusz-gpt).

It writes. It does not check, analyze or explain literature, and it is not a chat model.

## Example

Generated text, not Słowacki. The first line is the prompt:

```
Nad stepem wschodził księżyc, a w starym dworze
  W oknie stała panienka w czarnej sukni,
Oczy miała podkrążone, a usta
  Na wpół otwarte, i jak gdyby płakały.
Ona jedną z tych jest, co się nie śmieją,
  A za to płaczą z powodu rzeczy,
Które się nigdy nie spełnią, ani staną,
Lecz w niej, jak w kokoszy, są jaja czarne.
```

## Use

This repo holds only the adapter, 25 MB. The base model is downloaded separately, about 9.5 GB, after you accept its terms.

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "speakleash/Bielik-4.5B-v3"
tokenizer = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, "majkelo33/bielik-4.5b-beniowski-lora")

prompt = tokenizer.bos_token + "Nad stepem wschodził księżyc, a w starym dworze"
x = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to(model.device)
output = model.generate(**x, max_new_tokens=100, do_sample=True, temperature=0.8, top_p=0.9)
print(tokenizer.decode(output[0], skip_special_tokens=True))
```

## Results

Loss per character on cantos V and XII, which were not used in training. Lower is better. One run:

| Version | Test loss |
|---|---|
| Bielik 4.5B | 1.165 |
| With verses of *Beniowski* in the prompt | 1.114 |
| **With this adapter** | **1.080** |

## Training

- **Text:** ten cantos of *Beniowski*, about 254,000 characters, from [Wolne Lektury](https://wolnelektury.pl). The poem is in the public domain.
- **LoRA:** r = 16, alpha = 32, on `q_proj` and `v_proj`; 6,144,000 trained parameters
- **Settings:** learning rate 0.0002, batches of 4 blocks of 256 tokens, float16, seed 0. Three epochs, and the second was kept because it had the lowest validation loss.
- **Hardware:** a free Colab T4, 7 minutes
- **Base version:** `bbe76e983911839bb163138a65770ef0d2a9c18f`

## Limits

- The verses often lack sense, rhyme or a steady rhythm, and may repeat themselves.
- The base model may have seen *Beniowski* before, and the adapter may repeat lines from the poem. This was not checked.
- It inherits the biases of the base model and the language of a 19th-century poem.
