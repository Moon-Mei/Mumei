# Style Fine-Tune

Fine-tune a small open-weight LLM (default: Phi-3-mini, 3.8B) to write in
your speaking/texting style, using QLoRA so it fits on a GPU with less
than 8GB VRAM.

## How it works

- **QLoRA**: the base model is loaded in 4-bit and frozen. Small LoRA
  adapter layers (a few % of the parameter count) are the only thing
  trained. This is why it fits in limited VRAM, and why training is
  fast — you're not touching billions of frozen weights.
- **Style learning**: rather than teaching new facts, you're teaching
  *how* the model phrases things — word choice, punctuation habits,
  message length, tone, slang, etc. This works best with a few hundred
  to a few thousand examples of your actual text.

## 1. Setup

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# Install PyTorch matching your CUDA version first — see requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu121

pip install -r requirements.txt
```

Check `nvidia-smi` to confirm your GPU and VRAM, and confirm PyTorch sees it:

```bash
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 2. Add your data

Once your dataset is ready, drop the raw files into `data/raw/`. You do
NOT need to hand-format anything — `prepare_data.py` handles several
common shapes:

- Plain `.txt` (paragraphs of your writing, no speaker labels)
- Labeled chat `.txt` (`them: ... / you: ...` style, any label names)
- JSON or JSONL exports with sender/text-like fields
- CSV with sender/message columns

See the top of `prepare_data.py` for details on each format.

**Do a dry run first:**

```bash
python prepare_data.py --me-label "you" --dry-run
```

This prints a sample of what got parsed without writing anything —
check that it correctly picked out which lines are "you" before
committing. `--me-label` should match however your own name/handle
appears in the data (case-insensitive).

Once it looks right, drop `--dry-run`:

```bash
python prepare_data.py --me-label "you"
```

This writes `data/processed/train.jsonl` and `data/processed/val.jsonl`.

### Chat mode vs completion mode

Set in `config.py` via `TRAINING_MODE`:

- `"chat"` (default): learns to reply the way you reply, given what the
  other person said. Needs labeled back-and-forth data.
- `"completion"`: just learns to generate text that sounds like you,
  with no notion of "replying to" anything. Use this if your data is
  more like journal entries, captions, or you don't have clean
  conversational turns.

## 3. Train

```bash
python train.py
```

Defaults are tuned for <8GB VRAM (batch size 1, gradient accumulation
to simulate a bigger batch, 4-bit quantization). Expect training time
to scale with dataset size — a few hundred examples over 3 epochs is
typically minutes to a couple hours on a modern consumer GPU.

If it gets interrupted, resume with:

```bash
python train.py --resume output/checkpoints/checkpoint-<N>
```

If you hit an out-of-memory error, in `config.py` try, in order:
1. Lower `MAX_SEQ_LENGTH` (e.g. 512)
2. Increase `GRAD_ACCUMULATION_STEPS` instead of batch size
3. Switch `MODEL_NAME` to a smaller model (see comments in `config.py`)

## 4. Try it out

```bash
python inference.py
```

Drops you into an interactive prompt. Or run one-off:

```bash
python inference.py --prompt "hey are you around this weekend?"
```

## Notes / honest expectations

- A LoRA fine-tune on a few hundred/thousand messages will pick up
  surface style (phrasing, tone, common phrases, message length, typos
  vs proper grammar, etc.) well. It won't give the model your memories,
  relationships, or facts about your life unless those are literally in
  the training text.
- More epochs isn't always better — if outputs start looking identical
  to training examples, it's overfitting; dial back `NUM_EPOCHS` or add
  more varied data.
- Gated models (Llama family) need a Hugging Face access request +
  `huggingface-cli login`. Phi-3 and Qwen2.5 are open and need no
  approval, which is why Phi-3-mini is the default.
