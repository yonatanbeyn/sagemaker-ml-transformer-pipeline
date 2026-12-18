"""
inference_v6.py — SageMaker inference handler for the Qwen2.5-7B LoRA adapter.

At cold start: loads the 4-bit base model and attaches the LoRA adapter stored
in model_dir/lora_adapter/ (kept unmerged). Subsequent requests reuse it.

Input  (JSON): {"inputs": "your question here", "parameters": {...}}
Output (JSON): {"generated_text": "...", "input_tokens": N, "output_tokens": N}
"""

import json
import os
import torch

_model = None
_tokenizer = None

MAX_NEW_TOKENS_CAP = 1024
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.1   # low temperature → deterministic reasoning


def model_fn(model_dir):
    global _model, _tokenizer

    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel

    adapter_path = os.path.join(model_dir, "lora_adapter")
    meta_path = os.path.join(model_dir, "metadata.json")

    base_model = "Qwen/Qwen2.5-7B"
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            base_model = json.load(f).get("base_model", base_model)
    # Prefer the exact base the adapter was trained on (Unsloth may swap in its
    # pre-quantized 4-bit copy of the same base model), so train and serve match.
    with open(os.path.join(adapter_path, "adapter_config.json")) as f:
        base_model = json.load(f).get("base_model_name_or_path") or base_model
    print(f"[model_fn] base model: {base_model}")

    # Detect precision from hardware.
    use_cuda = torch.cuda.is_available()
    if use_cuda and torch.cuda.is_bf16_supported():
        compute_dtype = torch.bfloat16
    elif use_cuda:
        compute_dtype = torch.float16
    else:
        compute_dtype = torch.float32

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    _tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

    # Load base model with 4-bit quantization, then apply LoRA adapter.
    # Using standard HF APIs — no unsloth dependency at inference time.
    # (If base_model is already pre-quantized, its own quant config wins.)
    _model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        trust_remote_code=True,
    )
    # Keep adapter active (no merge_and_unload) — dequantizing 7B params is slow
    # and memory-heavy; PEFT inference with active LoRA is fine for serving.
    _model = PeftModel.from_pretrained(_model, adapter_path)
    _model.eval()

    # Warmup: compile CUDA kernels on a dummy input so the first real request
    # is not penalised by JIT compilation (which can take 30-120s on 7B models).
    if torch.cuda.is_available():
        dummy = _tokenizer("warmup", return_tensors="pt").to(_model.device)
        with torch.no_grad():
            _model.generate(**dummy, max_new_tokens=1, pad_token_id=_tokenizer.eos_token_id)
        print("[WARMUP] CUDA kernels compiled.")

    return _model


def input_fn(request_body, content_type="application/json"):
    if content_type == "application/json":
        return json.loads(request_body)
    return {"inputs": request_body.decode("utf-8")}


def predict_fn(data, model):
    prompt_text = data.get("inputs") or data.get("prompt") or ""
    params = data.get("parameters", {})

    max_new_tokens = min(
        int(params.get("max_new_tokens", DEFAULT_MAX_TOKENS)),
        MAX_NEW_TOKENS_CAP,
    )
    temperature = float(params.get("temperature", DEFAULT_TEMPERATURE))
    do_sample = temperature > 0.01

    messages = [
        {"role": "system", "content": "You are an expert math and coding assistant. Reason step-by-step."},
        {"role": "user", "content": prompt_text},
    ]
    inputs_text = _tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = _tokenizer(inputs_text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    # Training ends assistant turns with <|endoftext|> (the tokenizer's EOS);
    # <|im_end|> is kept as a stop token for adapters trained on the older template.
    stop_ids = [_tokenizer.eos_token_id, _tokenizer.convert_tokens_to_ids("<|im_end|>")]
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature if do_sample else 1.0,
            do_sample=do_sample,
            eos_token_id=stop_ids,
            pad_token_id=_tokenizer.eos_token_id,
        )

    generated_ids = outputs[0][input_len:]
    stopped = len(generated_ids) > 0 and int(generated_ids[-1]) in stop_ids

    return {
        "generated_text": _tokenizer.decode(generated_ids, skip_special_tokens=True).strip(),
        # raw_text keeps special tokens so the end-of-answer behaviour is visible.
        "raw_text": _tokenizer.decode(generated_ids, skip_special_tokens=False),
        "finish_reason": "stop" if stopped else "length",
        "input_tokens": input_len,
        "output_tokens": len(generated_ids),
    }


def output_fn(prediction, accept="application/json"):
    # Return only the body: the HuggingFace inference toolkit serialises whatever
    # comes back, so a (body, content_type) tuple arrived as a JSON list.
    return json.dumps(prediction)
