"""
下一个 Token 观察器 (Next-Token Observer)

功能包含：
1. show_tokens: 显示分词结果与对应的 token_id
2. show_top_probs: 显示下一个 token 的 Top-k 原始 logit 与 Softmax 概率
3. observe_next_token: 手写调节 temperature / top-k / top-p 并观察概率分布变化
4. get_token_rank: 计算指定 token 在给定层 logits 中的全词表排名（用于 Logit Lens 实验）
5. compare_generate: 对比贪心解码与不同 temperature 下的多步随机采样生成
"""

from __future__ import annotations

import argparse
from typing import Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"


def load_observer_model(model_id: str = DEFAULT_MODEL_ID):
    """加载分词器与因果语言模型。"""
    print(f"正在加载模型: {model_id} (CUDA 可用: {torch.cuda.is_available()})")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, device_map="auto")
    model.eval()
    print(f"模型已加载至设备: {model.device}")
    return tokenizer, model


def show_tokens(tokenizer, text: str) -> list[int]:
    """显示输入文本的分词结果与对应的 token_id。"""
    ids = tokenizer.encode(text, add_special_tokens=False)
    print(f"\n原文: {text!r} (共 {len(ids)} 个 token)")
    for idx, token_id in enumerate(ids):
        token_str = tokenizer.decode([token_id])
        print(f"  [{idx}] id={token_id:<8d} token={repr(token_str)}")
    return ids


def show_top_probs(tokenizer, model, text: str, k: int = 10) -> None:
    """显示下一个 token 的 Top-k 原始打分 (logit) 与 Softmax 概率。"""
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :].float()

    probs = torch.softmax(logits, dim=-1)
    top_probs, top_ids = torch.topk(probs, k=k)

    print(f"\n输入: {text!r} | Top-{k} 候选及概率:")
    for token_id, prob in zip(top_ids.tolist(), top_probs.tolist()):
        token_str = tokenizer.decode([token_id])
        raw_logit = logits[token_id].item()
        print(
            f"  {token_id:<8d} {repr(token_str):<10s} "
            f"logit={raw_logit:6.2f}  prob={prob * 100:6.2f}%"
        )


def get_token_rank(logits_1d: torch.Tensor, token_id: int) -> int:
    """计算指定 token_id 在 1 维词表打分张量中的排名（从 1 开始）。"""
    target_score = logits_1d[token_id]
    higher_mask = logits_1d > target_score
    return int(higher_mask.sum().item()) + 1


def observe_next_token(
    tokenizer,
    model,
    text: str,
    temperature: float = 1.0,
    top_k: int | None = 50,
    top_p: float = 1.0,
    show_n: int = 10,
) -> torch.Tensor:
    """手写实现 temperature -> top-k -> top-p 采样过滤，并打印最终概率分布。"""
    if temperature <= 0:
        raise ValueError("temperature 必须大于 0。")

    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits[0, -1, :].float()

    # 1. Temperature 缩放（必须在 softmax 之前）
    scaled_logits = logits / temperature

    # 2. Top-k 截断：仅保留得分最高的前 k 个候选，其余置为 -inf
    if top_k is not None and top_k > 0:
        top_k = min(top_k, scaled_logits.size(-1))
        kth_value = torch.topk(scaled_logits, top_k).values[-1]
        top_k_mask = scaled_logits < kth_value
        scaled_logits = scaled_logits.masked_fill(top_k_mask, float("-inf"))

    # 3. Top-p (Nucleus) 截断：按概率从高到低累加，超出 p 的长尾置为 -inf
    if top_p < 1.0:
        sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
        sorted_probs = torch.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)

        # 右移一位保底，确保第一个使累积概率跨过 top_p 的 token 会被保留
        remove_mask = cum_probs > top_p
        remove_mask[1:] = remove_mask[:-1].clone()
        remove_mask[0] = False

        sorted_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
        filtered_logits = torch.full_like(scaled_logits, float("-inf"))
        scaled_logits = filtered_logits.scatter_(0, sorted_indices, sorted_logits)

    # 4. 重新计算最终采样概率并打印
    final_probs = torch.softmax(scaled_logits, dim=-1)
    valid_count = int((final_probs > 0).sum().item())
    display_k = min(show_n, valid_count)
    top_probs, top_ids = torch.topk(final_probs, k=display_k)

    print(
        f"\n输入: {text!r} | T={temperature}, top_k={top_k}, top_p={top_p} "
        f"| 有效候选: {valid_count}"
    )
    for token_id, prob in zip(top_ids.tolist(), top_probs.tolist()):
        token_str = tokenizer.decode([token_id])
        bar = "█" * int(prob * 30)
        print(f"  {token_id:<8d} {repr(token_str):<10s} {prob * 100:6.2f}%  {bar}")

    return final_probs


def compare_generate(
    tokenizer,
    model,
    prompt: str,
    temps: Sequence[float] = (0.2, 1.0, 1.5),
    num_runs: int = 3,
    max_new_tokens: int = 40,
    top_k: int = 50,
    top_p: float = 0.9,
) -> None:
    """对比贪心解码与不同 temperature 下的多步随机采样生成。"""
    messages = [{"role": "user", "content": prompt}]
    formatted_prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer(formatted_prompt, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    print("\n=== 贪心解码 (do_sample=False) ===")
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
        )
    new_token_ids = output_ids[0, input_len:]
    print(tokenizer.decode(new_token_ids, skip_special_tokens=True))

    for temp in temps:
        print(f"\n=== 随机采样 temperature={temp} ===")
        for run_idx in range(num_runs):
            with torch.no_grad():
                output_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=True,
                    temperature=temp,
                    top_k=top_k,
                    top_p=top_p,
                )
            new_token_ids = output_ids[0, input_len:]
            generated_text = tokenizer.decode(new_token_ids, skip_special_tokens=True)
            print(f"第 {run_idx + 1} 次: {generated_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="下一个 Token 观察器 (Next-Token Observer)")
    parser.add_argument("--model", default=DEFAULT_MODEL_ID, help="Hugging Face 模型名称")
    parser.add_argument("--text", default="法国的首都是", help="用于单步观察的输入文本")
    parser.add_argument("--temperature", type=float, default=None, help="指定单个温度；默认自动对比 0.2/1.0/2.0")
    parser.add_argument("--top-k", type=int, default=50, help="Top-k 截断大小")
    parser.add_argument("--top-p", type=float, default=1.0, help="Top-p 核采样阈值")
    parser.add_argument("--show-n", type=int, default=10, help="展示前 N 个候选")
    parser.add_argument("--run-generate", action="store_true", help="是否同时运行多步 generate 对比实验")
    parser.add_argument("--prompt", default="写一句关于巴黎的短诗：", help="多步生成的提示词")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer, model = load_observer_model(args.model)

    show_tokens(tokenizer, args.text)
    show_top_probs(tokenizer, model, args.text, k=args.show_n)

    if args.temperature is not None:
        observe_next_token(
            tokenizer,
            model,
            args.text,
            temperature=args.temperature,
            top_k=args.top_k,
            top_p=args.top_p,
            show_n=args.show_n,
        )
    else:
        for temp in (0.2, 1.0, 2.0):
            observe_next_token(
                tokenizer,
                model,
                args.text,
                temperature=temp,
                top_k=args.top_k,
                top_p=1.0,
                show_n=args.show_n,
            )
        observe_next_token(
            tokenizer,
            model,
            args.text,
            temperature=1.0,
            top_k=args.top_k,
            top_p=0.6,
            show_n=args.show_n,
        )

    if args.run_generate:
        compare_generate(tokenizer, model, args.prompt)


if __name__ == "__main__":
    main()
