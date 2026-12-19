import argparse
import json
import os
from pathlib import Path

from replication.environments.assets import verify
from replication.real.inputs import PREFIX, digest, examples

NAMES = {"molmo": "molmo-so101-152569fe", "r15": "embodied-r15-c6765aae"}


def load_model(key, folder):
    os.environ["HF_HUB_OFFLINE"] = "1"
    verify(NAMES[key], folder)
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Select one visible CUDA device")
    torch.set_num_threads(2)
    torch.manual_seed(173)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    kw = {"local_files_only": True, "trust_remote_code": key == "molmo"}
    kwargs = dict(kw, use_fast=False) if key == "molmo" else kw
    processor = AutoProcessor.from_pretrained(str(folder), **kwargs)
    model = AutoModelForImageTextToText.from_pretrained(
        str(folder), dtype=torch.bfloat16, attn_implementation="sdpa", **kw
    ).to("cuda").eval()
    return processor, model


def decode(key, processor, model, frame, query):
    import numpy as np
    import torch
    from PIL import Image

    msg = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": query}]}]
    text = processor.apply_chat_template(msg, tokenize=False, add_generation_prompt=True)
    if text.count(query) != 1:
        raise ValueError("Unexpected prompt template")
    inputs = processor(text=[text + PREFIX[key]], images=[Image.fromarray(frame)],
                       return_tensors="pt", padding=True)
    encoded = inputs.pixel_values.detach().cpu().float().contiguous().numpy()
    if not np.isfinite(encoded).all() or inputs.input_ids.size(0) != 1 or inputs.attention_mask[0, -1].item() != 1:
        raise ValueError("Invalid single-image model input")
    prompt = processor.tokenizer.decode(inputs.input_ids[0].tolist(), skip_special_tokens=False,
                                        clean_up_tokenization_spaces=False)
    if query not in prompt or not prompt.endswith(PREFIX[key]):
        raise ValueError("Prompt or decoder prefix changed")
    patch = digest(encoded)
    n = inputs.input_ids.size(1)
    inputs = inputs.to("cuda")
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        output = model.generate(**inputs, max_new_tokens=64, do_sample=False, num_beams=1,
                                use_cache=True, pad_token_id=processor.tokenizer.pad_token_id)
    if not torch.equal(output[:, :n], inputs.input_ids):
        raise ValueError("Unexpected decoder prefix")
    tokens = output[0, n:].cpu().tolist()
    text = processor.tokenizer.decode(tokens, skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)
    return text, patch


def run(options):
    if options.output.exists():
        raise FileExistsError(options.output)
    key = options.model
    processor, model = load_model(key, options.weights)
    with options.output.open("x", encoding="utf-8") as dest:
        for tag, method, goal, camera, query, pixels in examples(options.prepared):
            response, features = decode(key, processor, model, pixels, query)
            row = dict(model=key, method=method, layout=tag[0], observation=tag,
                       goal=goal, camera=camera, prompt=query, prefix=PREFIX[key],
                       width=pixels.shape[1], height=pixels.shape[0], continuation=response,
                       rgb_sha=digest(pixels), features_sha=features)
            print(json.dumps(row, ensure_ascii=False), file=dest, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=sorted(NAMES), required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--prepared", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())
