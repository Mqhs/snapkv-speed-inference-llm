from transformers import StoppingCriteria
import time
import torch

class TimeRecordingCriteria(StoppingCriteria):
    def __init__(self, start_time):
        self.start_time = start_time
        self.first_token_time = None
        self.token_times = []
        self._last_time = start_time

    def __call__(self, input_ids, scores, **kwargs):
        cur_time = time.time()
        if self.first_token_time is None:
            self.first_token_time = cur_time - self.start_time
        else:
            self.token_times.append(cur_time - self._last_time)
        self._last_time = cur_time
        return False
    
def measure_generation(model, tokenizer, prompt, max_new_tokens=100, device="cuda"):
    """
    测量模型生成的显存/内存增量、TTFT、TPOT 和总耗时。
    """
    if device == "cuda":
        torch.cuda.empty_cache()
        mem_before = torch.cuda.memory_allocated() / 1024**2
    else:
        import psutil
        process = psutil.Process()
        mem_before = process.memory_info().rss / 1024**2

    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    start_time = time.time()
    criteria = TimeRecordingCriteria(start_time)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            stopping_criteria=[criteria],
            use_cache=True,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    end_time = time.time()
    total_time = end_time - start_time

    if device == "cuda":
        mem_after = torch.cuda.memory_allocated() / 1024**2 
        mem_increase = mem_after - mem_before
    else:
        mem_after = process.memory_info().rss / 1024**2
        mem_increase = mem_after - mem_before

    ttft = criteria.first_token_time
    if criteria.token_times:
        tpot = sum(criteria.token_times) / len(criteria.token_times)
    else:
        tpot = 0.0

    output_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return output_text, mem_increase, ttft, tpot, total_time
    
def compute_ppl(model, tokenizer, text, stride=512, max_length=1024, device="cuda"):
    """
    计算长文本的困惑度（Perplexity）
    """
    model.eval()
    encodings = tokenizer(text, return_tensors="pt")
    seq_len = encodings.input_ids.size(1)
    nll = 0.0
    n_tokens = 0

    for start in range(0, seq_len, stride):
        end = min(start + max_length, seq_len)
        if end - start < 512:
            continue
        input_ids = encodings.input_ids[:, start:end].to(device)
        with torch.no_grad():
            outputs = model(input_ids, labels=input_ids)
            loss = outputs.loss
            nll += loss.item() * (end - start)
            n_tokens += (end - start)

    avg_nll = nll / n_tokens
    ppl = torch.exp(torch.tensor(avg_nll)).item()
    return ppl