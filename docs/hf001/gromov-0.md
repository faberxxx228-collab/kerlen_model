---
dataset_info:
  features:
  - name: problem
    dtype: string
  - name: reflection
    dtype: string
  - name: conclusion
    dtype: string
  - name: analysis
    dtype: string
  - name: conversation
    list:
    - name: content
      dtype: string
    - name: role
      dtype: string
  splits:
  - name: train
    num_bytes: 16277680
    num_examples: 1569
  download_size: 6200406
  dataset_size: 16277680
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
license: apache-2.0
language:
- ru
pretty_name: Gromov 0
---

# Gromov-0
Unique 'cold-start' dataset inspired by DeepSeek R1 paper (https://arxiv.org/pdf/2501.12948, Section 2.3.1 'Cold start')  
Used for initial GRPO thinking gains to help pretraied model orient within thinking structure and useful formats.

### Main point:
The specificity of Gromov-0 dataset is that it **DOES NOT** contain any GRPO-emerged reflections and 'aha moments' leaving these for the training stage.  
It can be extremely useful because training on such dataset **DOES NOT FORCE** model to use pre-defined thinking structures.

### Contents:
**Mathematics**