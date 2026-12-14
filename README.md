## Overview

This branch contains the code for the simulations with visit counts in Appendix B of [*"D. Condorelli, M. Furlan (2024). Cheap Talking Algorithms"*](https://arxiv.org/abs/2310.07867). It differs from the [main](https://github.com/massimilianofurlan/rl_cheap_talk) branch in that each simulation also counts the visits to each state-message-action triple and, for each agent, the visits to each state-action pair in which the agent does not take a greedy action.

## Usage

Installation is as in the main branch. To run a batch of simulations use

```bash
julia --threads=auto --check-bounds=no main.jl -c=basecase -n=6 -N=1000 -b=BIAS -o=OUT_DIR -s
```

Replace ```BIAS``` with the sender's bias and ```OUT_DIR``` with the desired name for the output directory. The visit counts are saved in ```results.jld2``` as ```n_visits```, ```N_s``` and ```N_r```. Figures are generated from the main branch.
