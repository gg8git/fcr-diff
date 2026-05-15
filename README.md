# fcr-diff
failure conditioned reasoning for diffusion models

# setup

1. clone https://github.com/ML-GSAI/LLaDA# in main repository
`git clone git@github.com:ML-GSAI/LLaDA.git`
2. hf snapshot GSAI-ML/LLaDA-8B-Base in `./model` as `llada-8b-instruct`
3. put raw data (gsm8k, openai math) in `./data` -- can be done through baseline script


# scripts

## main scripts

### data
1. `baseline` for baseline measurements of the raw data
2. `prepare_mixed_data` to gather baseline data
3. `generate_critiques` to generate critiques for baseline data

### training
1. `precompute_llada_embeddings` to encode chains for llada conditioning
2. `train` to train cross attention module on data
3. `adversarial_check` to get statistics on model checkpoints

### results
1. `k_rollout_baseline` for vanilla llada 1pass, 2pass, 5pass w majority/oracle voting
2. `k_rollout_critiques` to generate critiques for failed 1pass vanilla llada
3. `k_rollout_pass2` to run second pass methods on failed 1pass vanilla llada examples
4. `k_rollout_aggregate` combine all the above

## testing scripts
1. `encoder_comparison_probe` to test different types of encoders
