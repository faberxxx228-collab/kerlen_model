---
dataset_info:
  features:
  - name: instruction
    dtype: string
  - name: answer
    dtype: string
  - name: conversation
    list:
    - name: content
      dtype: string
    - name: role
      dtype: string
  splits:
  - name: train
    num_bytes: 113857553
    num_examples: 32603
  download_size: 54070639
  dataset_size: 113857553
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train-*
license: apache-2.0
task_categories:
- question-answering
- text-generation
language:
- ru
pretty_name: Russian Easy Instructions
---

# Easy Russian Instructions
Fast instructions in conversational format, generaly used for injecting general knowledge.  
Dataset contains comprehensive instructions for easy tasks and general question answering

### Contents:
- Wikipedia / Factological knowledge
- History knowledge
- Basic programming understanding
- Basic math understanding
- Basic physics understanding
- Basic geography knowledge
- Basic biology knowledge 
  
### Format:
Formatted for instruction-tuning / instruction following tasks
