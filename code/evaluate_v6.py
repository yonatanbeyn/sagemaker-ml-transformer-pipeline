"""
evaluate_v6.py — score base vs fine-tuned Qwen2.5-7B on the GSM8K test split.

Runs as a SageMaker training job. Input channel "model" holds a v6 model.tar.gz
(LoRA adapter + tokenizer + serving code). The base model and the fine-tuned
model share one loaded copy of the weights: the fine-tuned conditions run with
the LoRA adapter on, the base conditions inside model.disable_adapter(). Same
GPU, 4-bit weights, decoding and scoring — the adapter is the only difference.

Conditions:
  base_fewshot    base, 4 worked GSM8K examples in plain text (how Qwen reports
                  its own GSM8K score) — the fair baseline
  base_chat       base, our chat template, zero-shot — shows the format handicap
  finetuned_chat  fine-tuned, our chat template, zero-shot — exactly as served

Writes eval.json (summary + paired significance tests) and predictions.jsonl
(every answer from every condition) to SM_MODEL_DIR, so they land in S3.
"""

import argparse
import glob
import json
import math
import os
import re
import subprocess
import sys
import tarfile
import time

parser = argparse.ArgumentParser()
parser.add_argument("--limit", type=int, default=0, help="0 = all 1,319 test problems")
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--max-new-tokens", type=int, default=512)
parser.add_argument("--shots", type=int, default=4)
args, _ = parser.parse_known_args()

MODEL_CHANNEL = os.environ.get("SM_CHANNEL_MODEL", "/opt/ml/input/data/model")
OUT_DIR = os.environ.get("SM_MODEL_DIR", "./eval_output")
WORK = "/tmp/v6_model"
SYSTEM_PROMPT = "You are an expert math and coding assistant. Reason step-by-step."
os.makedirs(OUT_DIR, exist_ok=True)


def pip_install(*pkgs):
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", *pkgs],
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr[-3000:])
        sys.exit(f"pip install failed: {pkgs}")


# ── 1. Unpack the model artifact ─────────────────────────────────────────────
tars = glob.glob(os.path.join(MODEL_CHANNEL, "**", "*.tar.gz"), recursive=True)
if not tars:
    sys.exit(f"No model.tar.gz found under {MODEL_CHANNEL}")
print(f"[1/5] Extracting {tars[0]}")
with tarfile.open(tars[0]) as tf:
    tf.extractall(WORK)
adapter_path = os.path.join(WORK, "lora_adapter")

# ── 2. Environment: same torch bootstrap as training, then the exact
#      transformers/peft versions that wrote this adapter (pinned at train time).
print("[2/5] Installing evaluation dependencies ...")
pip_install("--upgrade", "torch", "torchvision", "torchaudio",
            "--extra-index-url", "https://download.pytorch.org/whl/cu121")
# The DLC ships transformer-engine and flash-attn compiled against its original
# torch 2.3. After the torch upgrade they fail to load (undefined c10 symbols),
# and accelerate/transformers import them when present. Not used here; remove.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-y", "--quiet",
                "transformer-engine", "transformer_engine", "transformer-engine-cu12",
                "transformer-engine-torch", "flash-attn", "flash_attn"],
               capture_output=True, text=True)
for so in glob.glob(os.path.join(os.path.dirname(os.__file__), "site-packages",
                                 "transformer_engine*")):
    print(f"  removing leftover {so}")
    subprocess.run(["rm", "-rf", so])
with open(os.path.join(WORK, "code", "requirements.txt")) as f:
    serving_reqs = [l.strip() for l in f if l.strip() and not l.startswith("#")]
# One resolve, everything --upgrade: the DLC pre-installs old accelerate,
# datasets, numpy (1.26), pandas and pyarrow, and a plain install keeps those,
# which then clash with the new transformers/peft (e.g. accelerate missing
# clear_device_cache, pyarrow needing NumPy 2). transformers/peft stay at the
# exact versions pinned in the artifact.
pip_install("--upgrade", *serving_reqs, "accelerate", "datasets",
            "huggingface_hub", "safetensors", "numpy>=2.0", "pandas>=2.2.2", "pyarrow")
print(f"  pinned from artifact: {serving_reqs}")

# Preflight: import every library in a clean subprocess and report ALL failures
# at once, so a broken environment costs one short run, not one run per error.
PREFLIGHT = r"""
import importlib, sys
mods = ["numpy", "pandas", "pyarrow", "torch", "accelerate", "bitsandbytes",
        "datasets", "safetensors", "huggingface_hub", "transformers", "peft",
        "transformers.models.qwen2.modeling_qwen2", "peft.tuners.lora"]
bad = []
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"  ok   {m} {getattr(mod, '__version__', '')}")
    except Exception as e:
        bad.append(m); print(f"  FAIL {m}: {type(e).__name__}: {e}")
import torch
print(f"  cuda available: {torch.cuda.is_available()}, torch cuda {torch.version.cuda}")
if not torch.cuda.is_available():
    bad.append("cuda")
sys.exit(1 if bad else 0)
"""
r = subprocess.run([sys.executable, "-c", PREFLIGHT], capture_output=True, text=True)
print(r.stdout)
if r.returncode != 0:
    print(r.stderr[-3000:])
    os.system(f"{sys.executable} -m pip list 2>/dev/null | grep -iE "
              "'torch|numpy|pandas|arrow|accelerate|bitsandbytes|datasets|transformers|peft|hub|engine|flash'")
    fails = [l.strip() for l in r.stdout.splitlines() if "FAIL" in l]
    # sys.exit text becomes the job's FailureReason, which the workflow prints.
    sys.exit("Preflight import check failed: " + " | ".join(fails or [r.stderr[-500:]]))

import contextlib  # noqa: E402

import torch  # noqa: E402
from datasets import load_dataset  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

# ── 3. Load base + adapter once (identical to inference_v6.model_fn) ─────────
with open(os.path.join(adapter_path, "adapter_config.json")) as f:
    base_model = json.load(f).get("base_model_name_or_path") or "Qwen/Qwen2.5-7B"
print(f"[3/5] Loading {base_model} (4-bit) + LoRA adapter")
tok = AutoTokenizer.from_pretrained(adapter_path)
tok.padding_side = "left"  # decoder-only batching: pad on the left
if tok.pad_token_id is None:
    tok.pad_token = "<|vision_pad|>"
compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True, bnb_4bit_quant_type="nf4"),
    device_map="auto",
)
model = PeftModel.from_pretrained(model, adapter_path)
model.eval()
STOP_IDS = [tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")]

# ── 4. Data ──────────────────────────────────────────────────────────────────
test = load_dataset("openai/gsm8k", "main", split="test")
if args.limit:
    test = test.select(range(min(args.limit, len(test))))
shots = load_dataset("openai/gsm8k", "main", split="train").select(range(args.shots))
N = len(test)
print(f"[4/5] {N} test problems, {args.shots}-shot exemplars from the train split")

NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def to_number(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def extract_answer(text):
    """First '####' line if present (the model's own answer), else the last number."""
    marked = re.findall(r"####\s*(.*)", text)
    nums = NUM.findall(marked[0] if marked else text)
    if not nums:
        return None
    return to_number(nums[0] if marked else nums[-1])


golds = [to_number(re.search(r"####\s*(.*)", ex["answer"]).group(1)) for ex in test]
questions = [ex["question"] for ex in test]

chat_prompts = [
    tok.apply_chat_template(
        [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": q}],
        tokenize=False, add_generation_prompt=True)
    for q in questions
]
fewshot_prefix = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
fewshot_prompts = [f"{fewshot_prefix}Question: {q}\nAnswer:" for q in questions]


def run(name, prompts, adapter_on, stop_strings=None):
    """Greedy batched generation; prompts are length-sorted to minimise padding."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    texts, stopped, ntoks = [None] * len(prompts), [False] * len(prompts), [0] * len(prompts)
    ctx = contextlib.nullcontext() if adapter_on else model.disable_adapter()
    t0 = time.time()
    with ctx, torch.no_grad():
        for b in range(0, len(order), args.batch_size):
            idx = order[b:b + args.batch_size]
            enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True).to(model.device)
            gen_kwargs = dict(max_new_tokens=args.max_new_tokens, do_sample=False,
                              eos_token_id=STOP_IDS, pad_token_id=tok.pad_token_id)
            if stop_strings:
                gen_kwargs.update(stop_strings=stop_strings, tokenizer=tok)
            out = model.generate(**enc, **gen_kwargs)
            new = out[:, enc["input_ids"].shape[1]:]
            for j, i in enumerate(idx):
                ids = [t for t in new[j].tolist() if t != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=True)
                hit_stop_string = bool(stop_strings) and any(s in text for s in stop_strings)
                if stop_strings:
                    for s in stop_strings:
                        text = text.split(s)[0]
                texts[i] = text.strip()
                stopped[i] = any(t in STOP_IDS for t in ids) or hit_stop_string
                ntoks[i] = len(ids)
            print(f"  {name}: {min(b + args.batch_size, len(order))}/{len(order)} "
                  f"({time.time() - t0:.0f}s)", flush=True)
    preds = [extract_answer(t) for t in texts]
    correct = [p is not None and g is not None and abs(p - g) < 1e-4 for p, g in zip(preds, golds)]
    acc = sum(correct) / len(correct)
    return {
        "texts": texts, "preds": preds, "correct": correct,
        "summary": {
            "accuracy": round(acc, 4),
            "ci95": round(1.96 * math.sqrt(acc * (1 - acc) / len(correct)), 4),
            "correct": sum(correct),
            "stop_rate": round(sum(stopped) / len(stopped), 4),
            "no_answer_rate": round(sum(p is None for p in preds) / len(preds), 4),
            "avg_output_tokens": round(sum(ntoks) / len(ntoks), 1),
            "seconds": round(time.time() - t0, 1),
        },
    }


def mcnemar(a, b):
    """Paired test on the same questions: how often only A is right vs only B."""
    a_only = sum(x and not y for x, y in zip(a, b))
    b_only = sum(y and not x for x, y in zip(a, b))
    if a_only + b_only == 0:
        p = 1.0
    else:
        chi2 = (abs(a_only - b_only) - 1) ** 2 / (a_only + b_only)
        p = math.erfc(math.sqrt(chi2 / 2))
    return {"finetuned_only_correct": a_only, "other_only_correct": b_only, "p_value": round(p, 5)}


# ── 5. Run the three conditions ──────────────────────────────────────────────
print("[5/5] Generating ...")
results = {
    "base_fewshot": run("base_fewshot", fewshot_prompts, adapter_on=False, stop_strings=["Question:"]),
    "base_chat": run("base_chat", chat_prompts, adapter_on=False),
    "finetuned_chat": run("finetuned_chat", chat_prompts, adapter_on=True),
}

ft = results["finetuned_chat"]["correct"]
report = {
    "n": N,
    "base_model": base_model,
    "decoding": {"greedy": True, "max_new_tokens": args.max_new_tokens, "shots": args.shots},
    "conditions": {k: v["summary"] for k, v in results.items()},
    "comparisons": {
        "finetuned_vs_base_fewshot": mcnemar(ft, results["base_fewshot"]["correct"]),
        "finetuned_vs_base_chat": mcnemar(ft, results["base_chat"]["correct"]),
    },
}
with open(os.path.join(OUT_DIR, "eval.json"), "w") as f:
    json.dump(report, f, indent=2)
with open(os.path.join(OUT_DIR, "predictions.jsonl"), "w") as f:
    for i in range(N):
        row = {"id": i, "question": questions[i], "gold": golds[i]}
        for k, v in results.items():
            row[k] = {"pred": v["preds"][i], "correct": v["correct"][i], "text": v["texts"][i][:2000]}
        f.write(json.dumps(row, ensure_ascii=False) + "\n")

print("\n" + json.dumps(report, indent=2))
