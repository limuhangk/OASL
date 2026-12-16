import argparse
import copy
import os
from pathlib import Path

import torch

from experimentV7 import Experiment
from utils import set_seed


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATA_ROOT = os.environ.get("UEA_DATA_ROOT", str(PROJECT_ROOT / "data" / "UEA"))
DEFAULT_OUTPUT_DIR = str(PROJECT_ROOT / "outputs")

MODEL_CHOICES = ["SBMV7", "SBMV7_FIXED", "V7", "V7_FIXED", "V1005_TRI_GINI"]


def _str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected boolean value, got {value}")


def _none_or_float(value):
    if value is None:
        return None
    value = str(value).strip().lower()
    if value in {"none", "null", ""}:
        return None
    return float(value)


def get_args():
    parser = argparse.ArgumentParser(
        description="Shapelet V7: V6 Inception Occurrence + standalone Occ CE + fixed residual on UEA"
    )

    # ---------------- Data / model ----------------
    parser.add_argument("--data_root", type=str, default=DEFAULT_DATA_ROOT)
    parser.add_argument("--dataset", type=str, default="BasicMotions")
    parser.add_argument("--model", type=str, default="V7_FIXED", choices=MODEL_CHOICES)

    parser.add_argument("--num_shapelet", type=int, default=10)
    parser.add_argument("--scale_shapelet_len", type=str, default="0.05,0.1,0.2,0.3,0.5,0.8")
    parser.add_argument("--num_shapelet_per_scale", type=str, default="")
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--distance_func", type=str, default="euclidean", choices=["euclidean", "cosine", "pearson"])
    parser.add_argument("--memory_efficient", type=_str_to_bool, default=False)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--lambda_reg", type=float, default=0.1)
    parser.add_argument("--lambda_div", type=float, default=0.1)
    parser.add_argument("--pos_weight", action="store_true")

    # ---------------- Classification loss ----------------
    parser.add_argument("--lambda_sbm", type=float, default=1.0)
    parser.add_argument("--lambda_occ", type=float, default=1.0)
    parser.add_argument("--lambda_merged", type=float, default=1.0)
    parser.add_argument("--lambda_inception", type=float, default=1.0)
    parser.add_argument("--lambda_final", type=float, default=1.0)

    # ---------------- Occurrence V7 ----------------
    parser.add_argument("--occ_detach_shapelet", type=_str_to_bool, default=True)
    parser.add_argument("--occ_normalize_response", type=_str_to_bool, default=True)
    parser.add_argument("--occ_presence_gate", type=_str_to_bool, default=True)
    parser.add_argument("--occ_branch_channels", type=int, default=8)
    parser.add_argument("--occ_kernel_size", type=int, default=40)
    parser.add_argument("--occ_depth", type=int, default=3)
    parser.add_argument("--occ_dropout", type=float, default=0.0)
    parser.add_argument("--occurrence_rho", type=float, default=0.5)
    parser.add_argument("--occurrence_tau", type=float, default=0.1)

    # ---------------- Fixed residual fusion ----------------
    parser.add_argument("--fusion_detach_sbm", type=_str_to_bool, default=True)
    parser.add_argument("--occurrence_alpha", type=float, default=0.3)

    # ---------------- Training ----------------
    parser.add_argument("--lr", type=float, default=5e-3)
    parser.add_argument("--lr_decay", action="store_true")
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--train_epochs", type=int, default=100)
    parser.add_argument("--min_epochs", type=int, default=0)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--log_interval", type=int, default=10)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--gradient_clip", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--amp", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--multi_gpu", action="store_true")
    parser.add_argument("--test_only", action="store_true")
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR)

    args = parser.parse_args()
    args.data = "UEA"
    args.task_name = "classification"
    args.seq_len = None
    return args


def main():
    args = get_args()
    seeds = [0, 42, 1234, 8237, 2023] if args.seed == -1 else [copy.deepcopy(args.seed)]
    result_dir = Path(args.output_dir) / "result"
    result_dir.mkdir(parents=True, exist_ok=True)

    for i, seed in enumerate(seeds):
        set_seed(seed)
        args.seed = seed
        print(f"===== Dataset {args.dataset} | Experiment {i} seed={seed} | {args.model} =====", flush=True)

        experiment = Experiment(args)
        experiment.print_args()

        if not args.test_only:
            experiment.train()

        checkpoint_path = experiment.checkpoint_dir / "checkpoint.pth"
        experiment.model.load_state_dict(torch.load(checkpoint_path, map_location=experiment.device))
        test_loss, _ = experiment.test(save=True, result_dir=result_dir)

        print(
            f"Test | Loss {test_loss:.4f} | "
            f"SBM Accuracy {experiment.test_sbm_accuracy:.4f} | "
            f"Occ Accuracy {experiment.test_occ_accuracy:.4f} | "
            f"Merged Accuracy {experiment.test_merged_accuracy:.4f} | "
            f"Inception Accuracy {experiment.test_inception_accuracy:.4f} | "
            f"Final Accuracy {experiment.test_final_accuracy:.4f} | "
            f"Gini {experiment.test_eta_mean:.3f} | "
            f"Fusion {experiment.test_alpha_mean:.3f}"
        )

        if experiment.device.type == "cuda":
            torch.cuda.empty_cache()

    print(f"\nResults saved to: {result_dir / 'all_results.csv'}")


if __name__ == "__main__":
    main()
