import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import sys
sys.path.append("..")
from src.snapkv_hook import register_snapkv_hooks, remove_all_hooks
from src.metrics import measure_generation, compute_ppl
from src.utils import load_long_text_from_parquet, prepare_prompt

def main():
    model_name = "EleutherAI/pythia-70m"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    device = "cuda"
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    long_text = load_long_text_from_parquet("./data/0000.parquet")
    prompt, _ = prepare_prompt(long_text, tokenizer, max_length=8192)

    remove_all_hooks(model)

    print("===== 测试 Baseline（无 SnapKV） =====")
    text_base, mem_base, ttft_base, tpot_base, total_base = measure_generation(
        model, tokenizer, prompt, max_new_tokens=100, device=device
    )
    ppl_base = compute_ppl(model, tokenizer, long_text, device=device)
    print(f"内存增量: {mem_base:.2f} MB")
    print(f"TTFT:     {ttft_base:.4f} 秒")
    print(f"TPOT:     {tpot_base:.4f} 秒")
    print(f"总时间:   {total_base:.2f} 秒\n")
    print(f"困惑度:   {ppl_base:.4f}")

    register_snapkv_hooks(model, window_size=32, max_capacity_prompt=1024, kernel_size=5)

    print("===== 测试 SnapKV =====")
    text_snap, mem_snap, ttft_snap, tpot_snap, total_snap = measure_generation(
        model, tokenizer, prompt, max_new_tokens=100, device=device
    )
    ppl_snap = compute_ppl(model, tokenizer, long_text, device=device)
    print(f"内存增量: {mem_snap:.2f} MB")
    print(f"TTFT:     {ttft_snap:.4f} 秒")
    print(f"TPOT:     {tpot_snap:.4f} 秒")
    print(f"总时间:   {total_snap:.2f} 秒")
    print(f"困惑度:   {ppl_snap:.4f}")

    print("\n===== 对比结果 =====")
    print(f"内存节省:   {mem_base - mem_snap:.2f} MB  ({((mem_base - mem_snap)/mem_base)*100:.1f}%)")
    print(f"TTFT 变化:  {ttft_snap - ttft_base:.4f} 秒")
    print(f"TPOT 差异:  {tpot_snap - tpot_base:.4f} 秒")
    print(f"总时间差异: {total_snap - total_base:.2f} 秒")
    print(f"困惑度变化: {ppl_snap - ppl_base:.4f} ({((ppl_snap - ppl_base)/ppl_base)*100:.1f}%)")

if __name__ == "__main__":
    main()