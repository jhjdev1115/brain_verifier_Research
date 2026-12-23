"""Week-1 check on the RTX 5070 box: is this PyTorch build usable on Blackwell (sm_120)?

Run on the GPU machine (Linux or WSL2 recommended):
    python scripts/check_gpu.py
"""
import time

import torch
import torch.nn.functional as F


def timed(fn, reps=20):
    fn()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / reps


def main() -> None:
    print(f"torch {torch.__version__}, built for CUDA {torch.version.cuda}")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available: check the NVIDIA driver and that this is a CUDA build of torch")

    cap = torch.cuda.get_device_capability(0)
    arch = f"sm_{cap[0]}{cap[1]}"
    archs = torch.cuda.get_arch_list()
    free, total = torch.cuda.mem_get_info()
    print(f"device: {torch.cuda.get_device_name(0)}, capability {arch}, "
          f"memory {free / 2**30:.1f} / {total / 2**30:.1f} GiB free")
    print(f"compiled archs: {archs}")
    if arch not in archs:
        raise SystemExit(f"{arch} missing from this build: install a PyTorch wheel built for CUDA 12.8+ "
                         "(the default PyPI wheel from 2.12 on)")

    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    s = timed(lambda: x @ x)
    print(f"bf16 matmul 4096^3: {2 * 4096 ** 3 / s / 1e12:.1f} TFLOP/s")

    # Shape of the planned Tier-2 model: 16 frames x 64 tokens, d=384, 6 heads.
    q = torch.randn(16, 6, 1024, 64, device="cuda", dtype=torch.bfloat16)
    s = timed(lambda: F.scaled_dot_product_attention(q, q, q, is_causal=True))
    print(f"causal SDPA (batch 16, 1024 tokens): {s * 1e3:.2f} ms")

    torch.cuda.reset_peak_memory_stats()
    model = torch.nn.TransformerEncoder(
        torch.nn.TransformerEncoderLayer(384, 6, 1536, batch_first=True, norm_first=True), 8).cuda()
    opt = torch.optim.AdamW(model.parameters(), 3e-4)
    tokens = torch.randn(16, 1024, 384, device="cuda")
    mask = torch.nn.Transformer.generate_square_subsequent_mask(1024, device="cuda")

    def train_step():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = model(tokens, mask=mask, is_causal=True).float().pow(2).mean()
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)

    s = timed(train_step, reps=10)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"~{n_params:.0f}M-param transformer train step (batch 16 x 1024 tokens): {s * 1e3:.0f} ms, "
          f"peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB")
    print(f"-> about {s * 75_000 / 3600:.1f} h for 75K steps at this size")
    print("OK")


if __name__ == "__main__":
    main()
