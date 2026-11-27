#!/usr/bin/env bash

pretrain_all_from_scratch() (
    local project_dir task
    project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)" || return "$?"
    cd -- "$project_dir" || return "$?"

    #for task in base hover run target survive delivery; do
    for task in run target survive delivery; do
        printf 'Training %s from scratch\n' "$task"
        python -u train_continuous.py --task "$task" --total-timesteps 1000000 \
            --num-envs 8 --num-batch-env-steps 128 --vector-backend sync \
            --pretrained-model-path "pretrained/base/worker.pt" --target-dir "pretrained/$task" || return "$?"
    done
)

pretrain_all_from_scratch
