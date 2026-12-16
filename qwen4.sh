#!/bin/sh
# Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) on Xeon E5-2650 v3 + RX 7600 (8 GB) / 16 GB RAM.
#
# Key points:
#   * 64K context, single slot (native 1M, no rope scaling needed -> accuracy-neutral).
#   * NO speculative decoding: draft-mtp measured SLOWER than plain on this hardware
#     (15.6-16.5 tok/s vs 20.6 tok/s plain). The MTP draft forward costs ~134 ms per
#     draft step and yields only ~1.4 accepted tokens (~95 ms/token effective) vs the
#     48 ms/token plain step — it needs >60% acceptance of all 3 draft tokens every
#     step to break even; real text delivers 40-60%. Keep draft-mtp disabled below.
#   * To re-enable draft-mtp, insert (as REAL, uncommented lines with backslash
#     continuation, before -np):
#       --spec-type draft-mtp \
#       --spec-draft-n-max 3 \
#       --spec-draft-n-ubatch 16 \
#     NOTE: never put a '#' comment line that ends in '\' inside this exec block —
#     backslash-newline is joined before '#' is recognized, so the comment swallows
#     every argument that follows.
#   * Dense/attention/SSM weights and the larger expert layers stay on the GPU.
#   * Experts of the smaller MoE layers stay in system RAM (-ot below); --no-host makes
#     -ot CPU overrides land in plain RAM (not GTT), which removes the GTT ceiling that
#     previously capped offload at exactly 20 layers.
#   * The 20.27 GiB n-gram / PLE tensor is mmap'ed from SSD and read lazily
#     (-lm none + -lzm on); it is never copied into RAM or VRAM. --ple is REQUIRED:
#     the model declares split.count=2 but only file 00001 exists; the PLE file's
#     presence triggers the split-loader special case that tolerates the missing shard.
#   * token_embd=CPU kept in -ot so the 1017 MB embedding stays out of VRAM (no room;
#     VRAM peaks ~8.36 GB of the 8.57 GB ceiling).
#   * 10 physical cores only (SMT tested slower).
#
# Benchmarked at 32K context: ~427 tok/s prompt (30K-token prompt),
# ~19.5-20 tok/s generation.
# 64K plain (this config): ~20.6 tok/s generation, ~26 tok/s prompt, stable,
# VRAM peak ~8.36 GB / ceiling 8.57 GB, GTT ~27 MB (no pressure), RAM ~8.5 GB RSS,
# Xorg never at risk (watchdog guard on MemAvailable < 2 GB still recommended).
#
# --jinja enables OpenAI-compatible tool calling for OpenCode.
exec /home/ace/src-files/llama.cpp/build/bin/llama-server \
    -m /home/ace/AI/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --ple /home/ace/AI/Qwen4-GSQ-RCO/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    -c 65536 \
    -np 1 \
    -ngl 99 \
    -ot 'blk\.(0|1|7|13|14|15|16|19|20|21|23|24|25|27|29|30|31|32|34|35|36|38|39)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU,token_embd=CPU' \
    --no-host \
    -fa on \
    -t 10 \
    -tb 10 \
    --cpu-range 0-9 \
    --cpu-range-batch 0-9 \
    -b 4096 \
    -ub 512 \
    --cache-type-k q8_0 \
    --cache-type-v q8_0 \
    -lm none \
    -lzm on \
    --jinja \
    --cache-ram 1024 \
    --perf \
    --host 127.0.0.1 \
    --port 8080 \
    --alias qwen4
