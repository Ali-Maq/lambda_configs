pkill -f vllm  # Make sure old process is killed

MODEL_ROOT="/lambda/nfs/datasetmedgemma/.hf/hub/models--google--medgemma-27b-text-it"
SNAPSHOT=$(cat "$MODEL_ROOT/refs/main")
MODEL_DIR="$MODEL_ROOT/snapshots/$SNAPSHOT"

vllm serve "$MODEL_DIR" \
  --served-model-name medgemma27b \
  --dtype bfloat16 \
  --tensor-parallel-size 8 \
  --max-model-len 16384 \
  --max-num-seqs 96 \
  --gpu-memory-utilization 0.95 \
  --enable-chunked-prefill \
  --trust-remote-code \
  --api-key dummy
