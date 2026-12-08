#!/bin/sh
# Qwen4-35B-A3B (GSQ-RCO IQ3_XXS) on Xeon E5-2650 v3 + RX 7600 (8 GB) / 16 GB RAM.
#
# Key points:
#   * 32K context, single slot.
#   * Dense/attention/SSM weights and the larger expert layers stay on the GPU.
#   * Experts of the 19 smallest MoE layers stay in system RAM (-ot below) so the
#     GPU does not spill into GTT; GPU holds the 21 cheapest expert layers.
#   * The 20.27 GiB n-gram / PLE tensor is mmap'ed from SSD and read lazily
#     (-lm none + -lzm on); it is never copied into RAM or VRAM.
#   * 10 physical cores only (SMT tested slower).
#
# Benchmarked at 32K context: ~427 tok/s prompt (30K-token prompt),
# ~19.5-20 tok/s generation (previous config: ~4 tok/s generation).
#
# --jinja enables OpenAI-compatible tool calling for OpenCode.
exec /home/ace/src-files/llama.cpp/build/bin/llama-server \
    -m /home/ace/AI/Qwen4-GSQ-RCO/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf \
    --ple /home/ace/AI/Qwen4-GSQ-RCO/ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf \
    -c 32768 \
    -np 1 \
    -ngl 99 \
    -ot 'blk\.(7|13|15|16|19|20|21|23|24|25|27|29|30|31|32|34|35|36|38|39)\.ffn_(up|down|gate|gate_up)_(ch|)exps=CPU' \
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
