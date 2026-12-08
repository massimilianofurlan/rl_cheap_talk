# main experiment driver: runs N simulations for each bias in [0.0,0.5] under one config
# output dir feeds make_figures.jl. usage (from 'rl_cheap_talk'):
#   julia --threads NUM_THREADS scripts/run_experiment.jl -c CONFIG_SECTION -o OUT_DIR
# CONFIG_SECTION is a section of config.toml; run with --help for all options

using TOML
using ArgParse

function parse_commandline()
    arg_settings = ArgParseSettings(allow_ambiguous_opts=true)
    @add_arg_table! arg_settings begin
        # GAME SETTINGS
        "--config", "-c"
            arg_type = String
            help = "config section"
	        default = "basecase"
        "--out_dir", "-o"
            arg_type = String
            help = "output directory"
        "--n_simulations", "-N"
            arg_type = Int64
            help = "number of simulations"
            default = 100  
            range_tester = x -> x > 0
        "--deterministic"
            help = "run the deterministic simulation"
            dest_name = "det"
            action = :store_true
        "--save_visits"
            help = "flag to save visit counts"
            action = :store_true
        "--n_states", "-n"
            arg_type = Int64
            help = "number of states of the world"
            default = 6
            range_tester = x -> x > 0
        "--n_messages", "-m"
            arg_type = Int64
            help = "number of messages, set to -1 to have as many messages as in the sender-preferred equilibrium (default: n_states)"
            range_tester = x -> (x > 0 || x == -1)
        "--n_actions", "-a"
            arg_type = Int64
            help = "number of actions (default: 2*n_states-1)"
            range_tester = x -> x > 0
       "--step_bias"
            arg_type = Float32
            help = "space between points in [0.0,0.5]"
            default = 0.01f0
        "--loss", "-l"
            arg_type = String
            help = "utility functions: \"quadratic\", \"fourth\", \"power32\" or \"absolute\""
            default = "quadratic"
            range_tester = x -> x in ["quadratic", "fourth", "absolute", "power32"]
        "--distribution", "-d"
            arg_type = String
            help = "distribution over states: \"uniform\", \"increasing\", \"decreasing\", \"vshaped\", \"binomial\""
            default = "uniform"
            dest_name = "dist"  
            range_tester = x -> x in ["uniform", "increasing", "decreasing" , "vshaped", "binomial"] 
    end
    parsed_args = parse_args(arg_settings)
    # default n_messages is n_states
    if parsed_args["n_messages"] == nothing
        parsed_args["n_messages"] = parsed_args["n_states"]
    end
    # default n_actions is 2 * n_states - 1
    if parsed_args["n_actions"] == nothing
        parsed_args["n_actions"] = 2 * parsed_args["n_states"] - 1
    end
    return parsed_args
end

const n_cpus = Threads.nthreads()
const config = parse_commandline()

const n_simulations = config["n_simulations"]
const n_states = config["n_states"]
const n_messages = config["n_messages"]
const n_actions = config["n_actions"]
const set_biases = 0.0f0:config["step_bias"]:0.5f0
const loss = config["loss"]
const distr = config["dist"]
const out_dir = config["out_dir"]
const config_section = config["config"]
const det = config["det"] ? ["--det"] : String[]
const save_visits = config["save_visits"] ? ["--save_visits"] : String[]

for bias in set_biases
    # cycle over bias
    start_time = time()
	print("b = ", bias, "\t| ")
	run(`julia --check-bounds=no --threads=$n_cpus main.jl
	            -n=$n_states -m=$n_messages -a=$n_actions -b=$bias -N=$n_simulations -l=$loss -d=$distr 
					-o=$out_dir -c=$config_section -r -q $det $save_visits`
		)
    end_time = time()
    println(round(end_time - start_time, digits=1),"sec")
end

rm("$out_dir/temp",recursive=true,force=true)
