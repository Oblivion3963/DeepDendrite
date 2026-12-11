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
if not os.path.isdir("./x86_64") and not os.path.isdir("./aarch64"):
    run_cmd([NRNIVMODL, "../../src/all_mechanisms"])

# generate binary dataset file for DeepDendrite
# @param1: original dataset file (*.npz)
# @param2: folder to save binary dataset file
# stim_img_train and stim_img_test are generated
run_cmd([PYTHON, "gen_bin_data.py", "../data/img_data/mnist.npz", "../data/bin_data/mnist"])

# generate HPC-Net for training
# @param1: batch_size (16)
# @param2: folder to save model
if not os.path.isdir("./coredat/hpcnet_train_batch16"):
    run_cmd([PYTHON, "./batch_train_netstim.py", "16", "./coredat/hpcnet_train_batch16"])

# train HPC-Net with DeepDendrite (GPU), save weights after 30 epochs
run_cmd([
    DEEPDENDRITE,
    "-d", "./coredat/hpcnet_train_batch16",
    "-e", "5625010", "-dt", "0.25", "-v", "0",
    "--nonv-gap", "1", "--need-record", "1",
    "--rec-file", "./coredat/hpcnet_train_batch16/30epochs_weights",
    "--input-file", "../data/bin_data/mnist/stim_img_train",
    "--training", "1", "--testing", "0",
    "--batchsize", "16", "--cell-permute", "3", "--cell-nthread", "16", "--gpu",
])

# convert the saved weights from binary file to .npy format
run_cmd([
    PYTHON, "./read_file_by_col.py",
    "--input_file", "./coredat/hpcnet_train_batch16/30epochs_weights",
    "--output_file", "./coredat/hpcnet_train_batch16/30epochs_weights.npy",
])

# generate HPC-Net for testing
if not os.path.isdir("./coredat/hpcnet_test_batch16"):
    run_cmd([PYTHON, "./batch_test_netstim.py", "16", "./coredat/hpcnet_test_batch16"])

# generate file for setting values of all weights in testing
run_cmd([
    PYTHON, "gen_param_val_file.py",
    "./coredat/hpcnet_train_batch16/30epochs_weights.npy",
    "./coredat/hpcnet_test_batch16/weights",
    "./coredat/hpcnet_test_batch16/weights_param_val",
])

# test HPC-Net with DeepDendrite (GPU)
run_cmd([
    DEEPDENDRITE,
    "-d", "./coredat/hpcnet_test_batch16",
    "-e", "31260", "-dt", "0.25", "-v", "0",
    "--nonv-gap", "1", "--need-record", "1",
    "--rec-file", "./coredat/hpcnet_test_batch16/test_outputs_soma_v",
    "--input-file", "../data/bin_data/mnist/stim_img_test",
    "--param-val", "./coredat/hpcnet_test_batch16/weights_param_val",
    "--training", "0", "--testing", "1",
    "--batchsize", "16", "--cell-permute", "3", "--cell-nthread", "16", "--gpu",
])

# convert the output of HPCNet in testing from binary file to .npy format
run_cmd([
    PYTHON, "read_file_by_col.py",
    "--input_file", "./coredat/hpcnet_test_batch16/test_outputs_soma_v",
    "--output_file", "./coredat/hpcnet_test_batch16/test_outputs_soma_v.npy",
    "-t",
])

# calculate the classification accuracy
run_cmd([
    PYTHON, "./cal_core_acc.py",
    "./coredat/hpcnet_test_batch16/test_outputs_soma_v.npy",
    "../data/img_data/mnist_test_labels.npy",
])
