## Overview

This branch contains the code for the simulations with a positive discount factor in Appendix C of [*"D. Condorelli, M. Furlan (2024). Cheap Talking Algorithms"*](https://arxiv.org/abs/2310.07867). It differs from the [main](https://github.com/massimilianofurlan/rl_cheap_talk) branch in that each agent's update adds to the reward the discounted maximum Q-value in the state the agent observes in the next period.

## Usage

Installation is as in the main branch. To run a batch of simulations use

```bash
julia --threads=auto --check-bounds=no main.jl -c=basecase -n=6 -N=1000 -b=BIAS -o=OUT_DIR -s
```

Replace ```BIAS``` with the sender's bias and ```OUT_DIR``` with the desired name for the output directory. The discount factor is the entry ```delta``` in the [config](config.toml) file. Tables are generated from the main branch.
