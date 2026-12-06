import os
import numpy as np
import pickle
import warnings
warnings.filterwarnings("ignore")

import torch
import torch.nn as nn

from train import train_multi_runs
from args import get_args, check_args






if __name__ == "__main__":

    # avoid error of Jupyter's IPython console
    __spec__ = "ModuleSpec(name='builtins', loader=<class '_frozen_importlib.BuiltinImporter'>)"


    args = get_args()
    check_args(args)
    result = train_multi_runs(args)

    
    # write the args and result to a file. To load: args, result = pickle.load(open("trial.p","rb"))
    out_dir = os.path.dirname(args.filename)  # (group7) create the output folder if needed
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    pickle.dump([args, result], open(args.filename, "wb"))

    # (group7) the paper's final accuracy: mean test accuracy over evaluation points with t >= 0.9T
    t_list, test_acc = np.asarray(result["t_list"]), np.asarray(result["test_acc"])
    last = t_list >= 0.9 * args.num_iters
    if not last.any():  # very short runs (T < 10) have no point in [0.9T, T): use the last one
        last[-1] = True
    print(f"final_acc (mean of test_acc for t >= 0.9T, {int(last.sum())} points) = {test_acc[last].mean():.4f}")
    print(f"saved: {args.filename}")
    print("Complete!")


