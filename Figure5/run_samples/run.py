import os
import shutil
import subprocess
import sys

NRNIVMODL = os.environ.get("NRNIVMODL", shutil.which("nrnivmodl") or "nrnivmodl")
DEEPDENDRITE = os.environ.get("DEEPDENDRITE_BIN", "../../install/bin/deepdendrite")
PYTHON = sys.executable


def run_cmd(cmd):
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


# Compile MOD mechanisms using system NEURON 9.0.2
run_cmd([NRNIVMODL, "../../src/all_mechanisms"])

# Generate model with fully distributed spines
if not os.path.isdir("./coredat/coredat_1150cell_400_1.0hz_back_noise_1.3spine"):
    run_cmd([PYTHON, "gen_model.py", "1.3"])

# Simulate with DeepDendrite (GPU)
run_cmd([
    DEEPDENDRITE,
    "-d", "./coredat/coredat_1150cell_400_1.0hz_back_noise_1.3spine",
    "-e", "1000", "-v", "-86",
    "--cell-permute", "3", "--cell-nthread", "32", "--gpu",
])
shutil.move("out.dat", "spk_full_spine.dat")

# Calculate spike probability and plot figure for full spine models
run_cmd([PYTHON, "gen_fig.py", "spk_full_spine.dat", "fig_prob_full_spine.png"])

# Generate few spine model
if not os.path.isdir("./coredat/coredat_1150cell_400_1.0hz_back_noise_nospine"):
    run_cmd([PYTHON, "gen_model.py", "0"])

# Simulate few spine models with DeepDendrite (GPU)
run_cmd([
    DEEPDENDRITE,
    "-d", "./coredat/coredat_1150cell_400_1.0hz_back_noise_nospine",
    "-e", "1000", "-v", "-86",
    "--cell-permute", "3", "--cell-nthread", "16", "--gpu",
])
shutil.move("out.dat", "spk_few_spine.dat")

# Calculate spike probability and plot figure for few spine models
run_cmd([PYTHON, "gen_fig.py", "spk_few_spine.dat", "fig_prob_few_spine.png"])
