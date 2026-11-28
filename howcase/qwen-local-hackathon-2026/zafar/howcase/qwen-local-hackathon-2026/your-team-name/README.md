# Physics Problem Parser

## What it does
A small local model reads a physics word problem and returns JSON with three keys: `topic` (kinematics, forces, energy, circuits or waves), `given` (symbols with values and units copied from the problem) and `find` (the symbol being asked for). It does not solve the problem. The JSON can be passed to a few lines of ordinary code that apply the right formula.

## Why we built it
Word problems are text, and formulas need structured values. A small model can do the reading step on a laptop while ordinary code does the arithmetic, so the model never has to do the math. The base Qwen3-1.7B did not reliably follow the output rules (raw JSON only, fixed symbols, fixed unit spelling). For example, on one held-out problem its answer had the right content but was wrapped in a markdown code fence. Fine-tuning was used to teach those rules from examples.

## Dataset
- 60 examples: 40 train, 10 validation, 10 held-out evaluation (2 per topic in each split).
- Problems and labels were generated with FILL_IN: name of the AI chat tool(s) you used, following one fixed rules prompt, then filtered by a script (valid keys, allowed symbols and units, no duplicate questions). FILL_IN: one honest sentence on how much you reviewed by hand.
- The same generator wrote the held-out set, so the score may be optimistic.
- No third-party datasets were used. FILL_IN: delete this line if you copied problems from any textbook or website.
- The data is not published separately.

## Training
- Base model: FILL_IN: exact model id and revision from run.json (model_id, loaded_base_revision). Qwen3-1.7B, Apache-2.0 license.
- Method: QLoRA (4-bit base model with a LoRA adapter) using Unsloth and TRL's SFTTrainer, in the finetune-anywhere Colab notebook.
- Hyperparameters: FILL_IN: copy "settings" from run.json (rank, alpha, learning rate, epochs, batch size, gradient accumulation, max sequence length).
- Software versions: FILL_IN: copy "package_versions" from run.json.
- Hardware: free Colab T4 GPU. Measured training time: FILL_IN: training_seconds from run.json seconds.
- Exported to GGUF with Q4_K_M quantization.

## Run it locally
Model: FILL_IN: your public Hugging Face repo link (file `Qwen3-1.7B.Q4_K_M.gguf`, about 1.1 GB).

Create a file called `Modelfile` containing the lines below. The system prompt must be exactly this text, because the model was trained with it.

```
FROM hf.co/FILL_IN-username/FILL_IN-repo:Q4_K_M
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

- Runtime: FILL_IN: Ollama version. Quantization: Q4_K_M. Temperature 0.
- Context length: FILL_IN: your setting, or the Ollama default.
- Tested on: FILL_IN: CPU, RAM, OS, GPU if any. Memory use about FILL_IN: GB, speed about FILL_IN: tokens per second (from `ollama run physics-parser --verbose`).

## Before and after
Both models were scored on the same 10 held-out problems with the same prompts and greedy decoding (no sampling), measured before GGUF export. A match means the output parses as JSON and equals the reference exactly.

| Model | Exact matches (10 held-out) |
| --- | --- |
| Base Qwen3-1.7B | 0 / 10 |
| Fine-tuned | 7 / 10 |

Example held-out prompt (full text is in `model.yaml`):

> A model rocket launched from rest accelerates upward at 18 m/s^2 for 0.75 s. What velocity does it attain?

- Reference and fine-tuned output: `{"topic": "kinematics", "given": {"v0": "0 m/s", "a": "18 m/s^2", "t": "0.75 s"}, "find": "v"}`
- Base output: FILL_IN: copy the base output for this row from comparison.md, unchanged.

How we judged: exact match is strict, so formatting differences count as misses. The base model's output for the cyclist problem was correct in content but wrapped in a code fence, which counted as a miss. Part of the 0 to 7 improvement is learning the output format, not only extracting better values.

Failures and limitations (3 of 10 held-out problems were still wrong after fine-tuning):
- Cyclist problem ("covers 147 m in 21 s"): the tuned model returned `{"v0": "0 m/s", "a": "0 m/s^2"}` instead of `d` and `t`. It invented values for a constant-speed problem.
- Hiker problem ("gaining 950 m in elevation"): both models wrote `d` instead of `h`.
- Voltage problem (35 ohm resistor): the tuned model added `"V": "unknown"` to `given`, which the rules forbid.
- Ten held-out examples is a small sample, so a single problem moves the score by 10 points.

## What we learned
FILL_IN: write 2 to 4 sentences in your own words. Facts from this run you can use: the base model often understood the problem but ignored the formatting rules; the failures point to gaps in the training data (few constant-speed examples, few elevation phrasings); a note claiming the base model got a row right turned out to be wrong, so claims need checking against the real outputs; next step would be adding examples for the weak cases and retraining.

## Team
FILL_IN: your name and GitHub profile link. Built with the finetune-anywhere notebook, Qwen3, Unsloth, TRL and Ollama. Dataset generated with FILL_IN: tool name.
