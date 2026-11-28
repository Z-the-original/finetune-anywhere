# Physics Problem Parser

## What it does
A small local model reads a physics word problem and returns JSON with three keys: `topic` (kinematics, forces, energy, circuits or waves), `given` (symbols with values and units copied from the problem) and `find` (the symbol being asked for). It does not solve the problem. The JSON can be passed to a few lines of ordinary code that apply the right formula, so the model never has to do the arithmetic.

## Why we built it
Word problems are text, and formulas need structured values. A small model can do the reading step on a laptop while ordinary code does the math. The base Qwen3-1.7B often understood the problems but did not follow the output rules (raw JSON only, fixed symbols, `m/s^2` spelling): on 5 of 10 held-out problems its content was right but it wrapped the JSON in a markdown code fence or wrote `m/s²`, and on 3 more it got the content wrong. Fine-tuning was used to teach the rules from examples.

## Dataset
- 60 examples: 40 train, 10 validation, 10 held-out evaluation. Each of the five topics has 8 train, 2 validation and 2 held-out rows.
- All problems and labels were generated with DeepSeek under one fixed rules prompt, then filtered by a script (valid keys, allowed symbols and units, no duplicate questions). The held-out failures were re-checked by hand against the problem text.
- The same generator wrote the held-out set, so the score may be optimistic.
- The data is not published separately.

## Training
- Base model: `Qwen/Qwen3-1.7B` (Apache-2.0), revision `a972f4304f86a0a705d35b378d7a7675d58063a7`.
- Method: QLoRA (4-bit base model, LoRA adapter) with Unsloth and TRL SFTTrainer, using the finetune-anywhere Colab notebook (repository commit `f0cfd051e4077d6e904991fcd392157d2d3a814a`).
- Hyperparameters: LoRA rank 16, alpha 32, learning rate 2e-4, 3 epochs, batch size 1 with gradient accumulation 4 (effective batch 4), max sequence length 1024, seed 42, thinking mode off.
- Software: unsloth 2026.11.12, torch 2.14.1+cu130, transformers 4.57.6, trl 0.22.2, peft 0.21.2, datasets 4.3.0, Python 3.13.16.
- Hardware: free Colab Tesla T4 (15 GB). Training took 122.6 s (30 steps), peak GPU memory 5.8 GiB. Validation loss fell from 0.943 (epoch 1) to 0.230 (epoch 2) to 0.190 (epoch 3).
- Exported to GGUF Q4_K_M (1,107,409,408 bytes, about 1.1 GB). The export took 11.3 minutes.

## Run it locally
Model: https://huggingface.co/zafar-original/qwen3-1.7b-physics-parser (file `Qwen3-1.7B.Q4_K_M.gguf`).

Create a file called `Modelfile` containing the lines below. The system prompt must be exactly this text, because the model was trained with it.

```
FROM hf.co/zafar-original/qwen3-1.7b-physics-parser:Q4_K_M
PARAMETER temperature 0
SYSTEM """Extract the structure of a physics word problem. Return only JSON with exactly the keys topic, given and find.
- topic is one of: kinematics, forces, energy, circuits, waves.
- given maps a symbol to a string made of the number and the unit, copied from the problem. Do not convert units or calculate anything.
- Allowed symbols: v0 (initial velocity), v (final or constant velocity, or wave speed), a (acceleration), t (time), d (distance or displacement), m (mass), F (force), h (height), E (energy), W (work), P (power), V (voltage), I (current), R (resistance), f (frequency), wl (wavelength), T (period). Never invent other symbols.
- Allowed units, written exactly like this: m, s, m/s, m/s^2, kg, N, J, W, V, A, ohm, Hz.
- If the problem says an object starts from rest or is dropped, include v0 as "0 m/s".
- If the problem says an object is dropped or falls freely, include a as "9.8 m/s^2".
- Never include the quantity being asked for in given.
- find is the symbol of the quantity asked for. If several are asked, use the first one."""
```

Then run:

```
ollama create physics-parser -f Modelfile
ollama run physics-parser
```

Then type a problem, for example: `A cyclist cruising steadily along a flat road covers 147 m in 21 s. What is her speed?`

- Runtime: Ollama 0.40.19. Quantization: Q4_K_M. Temperature 0. Context length: Ollama default (the Modelfile does not set `num_ctx`).
- Tested on: Intel Core i7-1355U laptop with 16 GB RAM, Windows 11. We did not record memory use or tokens per second.

## Before and after
Both models answered the same 10 held-out problems with the same prompts and greedy decoding (no sampling), measured before GGUF export. Strict scoring means the output parses as JSON and equals the reference exactly. Format-tolerant scoring does the same but ignores markdown code fences and accepts `m/s²` for `m/s^2`.

| Model | Strict exact match | Format-tolerant match |
| --- | --- | --- |
| Base Qwen3-1.7B | 0 / 10 | 5 / 10 |
| Fine-tuned | 7 / 10 | 7 / 10 |

Example held-out prompt: *A 320 kg motorcycle accelerates at 4.5 m/s^2. What net force is required?*

- Reference: `{"topic": "forces", "given": {"m": "320 kg", "a": "4.5 m/s^2"}, "find": "F"}`
- Base output: JSON with `topic` and `find` correct but `given` filled with invented symbols and bare units (`"v0": "0 m/s"`, `"v": "m/s"`, `"a": "m/s^2"`, `"t": "s"`, `"d": "m"`, `"m": "kg"`, `"F": "N"`), with none of the real values. The full output is in `model.yaml`.
- Fine-tuned output: `{"topic": "forces", "given": {"m": "320 kg", "a": "4.5 m/s^2"}, "find": "F"}` (exact match).

What fine-tuning changed: on 5 problems it removed code fences or `m/s²` while the content was already right, so most of the 0 to 7 strict gain is output format. On 3 problems it fixed real content errors (wrong topic on the wire problem, wrong `given` and `find` on the light-wave problem, the motorcycle problem above).

Failures and limitations (3 of 10 held-out problems were still wrong after fine-tuning):
- Cyclist problem ("covers 147 m in 21 s"): the tuned model returned `{"v0": "0 m/s", "a": "0 m/s^2"}` instead of `d` and `t`. This is a regression, because the base model's content was correct (it only had a code fence).
- Hiker problem ("gaining 950 m in elevation"): both models wrote `d` instead of `h`.
- Voltage problem (35 ohm resistor): both models added `"V": "unknown"` to `given`, which the rules forbid.
- Ten held-out examples is a small sample, so one problem moves the score by 10 points.

## What we learned
Most of the visible gain came from teaching the output format (raw JSON, exact unit spelling), and a smaller part from fixing wrong content on a few problems. The remaining failures point to gaps in the 40 training examples: few constant-speed problems, few elevation phrasings, and no rows that show a quantity being asked for without listing it as unknown. Reading the raw outputs mattered more than the headline score, because strict matching hid that the base model was already right on half the problems. Next we would add examples for those weak cases and retrain.

## Team
Zafar ul Islam (https://github.com/Z-the-origial). Built with the finetune-anywhere notebook, Qwen3, Unsloth, TRL and Ollama. Dataset generated with DeepSeek.
