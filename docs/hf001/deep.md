---
dataset_info:
  features:
  - name: prompt
    dtype: string
  - name: answer
    dtype: string
  splits:
  - name: train
    num_bytes: 206742181
    num_examples: 45692
  download_size: 103972952
  dataset_size: 206742181
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
license: apache-2.0
language:
- ru
---
This dataset is completly identical to attn-signs/ru-instructions

# Russian Instructions
Dataset for instruction tuning of russian and multilingual models. Contains analysis, formatting, math and coding task.

Synthesized by attn-signs from GPT-OSS-120B.