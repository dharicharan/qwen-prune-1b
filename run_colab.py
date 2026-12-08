import os
import subprocess
import sys

SESSION_ID = sys.argv[1] if len(sys.argv) > 1 else "2f52b9"
COLAB_BIN = os.path.join(os.path.expanduser("~"), ".local", "bin", "colab.exe")
CMD = (
    "!mkdir -p /kaggle/working && "
    "ln -sfn /content/qwen-prune-1b/src /kaggle/working/src && "
    "ln -sfn /content/qwen-prune-1b/kaggle_run/data /kaggle/working/data && "
    "ln -sfn /content/qwen-prune-1b/kaggle_run/ffn_scores.json /kaggle/working/ffn_scores.json && "
    "cd /content/qwen-prune-1b && python kaggle_run/train.py"
)

subprocess.run(
    [COLAB_BIN, "exec", "-s", SESSION_ID, "--timeout", "0"],
    input=f"{CMD}\n",
    text=True,
    check=True,
)
