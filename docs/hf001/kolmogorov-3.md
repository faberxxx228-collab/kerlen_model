---
dataset_info:
  features:
  - name: problem
    dtype: string
  - name: solution
    dtype: string
  - name: conversation
    list:
    - name: content
      dtype: string
    - name: role
      dtype: string
  splits:
  - name: train
    num_bytes: 110277248
    num_examples: 13572
  download_size: 46885347
  dataset_size: 110277248
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
license: apache-2.0
task_categories:
- question-answering
language:
- ru
tags:
- code
- math
pretty_name: Kolmogorov-3-Russian
---

# Kolmogorov-3
Carefully selected, checked and formatted olympiad-level russian math instruction dataset.  
Contains olympiad/university/science-level tasks from various sources.  
  
The dataset is a merge of 3 different math/code-to-math datasets, included by examples provided by Attention Signs

### Contents:
**Mathematics**
- Pre-algebra
- Pre-calculus
- Calculus
- Algebra
- Number theory
- Geometry
- Probability theory
- Set theory
- Mathematical proofs
  
**Code**
- Code-to-math problems
- Algorithms

### Formats:
Dataset is formatted in conversation manner, can be also used for GRPO problem-answer training