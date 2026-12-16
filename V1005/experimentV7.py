from datetime import datetime
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score

from modelV7 import ShapeBottleneckModel, TriGiniShapeBottleneckModel
from uea_loader import build_uea_loader
from utils import ClassificationResult, EarlyStopping, convert_to_hms, gini_coefficient


def compute_shapelet_score(shapelet_distances, cls_weights, y_pred, y_true):
    score = shapelet_distances @ F.relu(cls_weights.T) / shapelet_distances.shape[-1]
    score_correct = score[y_pred == y_true]
    class_correct = y_true[y_pred == y_true]
    if score_correct.numel() == 0:
        return 0.0
    return score_correct.gather(-1, class_correct.unsqueeze(1)).mean().item()


def _get(args, name, default):
    value = getattr(args, name, None)
    return default if value is None else value


class Experiment:
    model_dict = {
        "SBMV7": ShapeBottleneckModel,
        "SBMV7_FIXED": ShapeBottleneckModel,
        "V7": ShapeBottleneckModel,
        "V7_FIXED": ShapeBottleneckModel,
        "V1005_TRI_GINI": TriGiniShapeBottleneckModel,
    }

    def __init__(self, args):
        self.args = args
        self._set_model_mode()
        self.args.root_path = os.path.join(self.args.data_root, self.args.dataset)

        self.train_data, self.train_loader = build_uea_loader(args, flag="TRAIN")
        self.test_data, self.test_loader = build_uea_loader(args, flag="TEST")
        self.val_data, self.val_loader = build_uea_loader(args, flag="TEST")

        self.args.seq_len = max(self.train_data.max_seq_len, self.test_data.max_seq_len)
        self.args.enc_in = self.train_data.feature_df.shape[1]
        self.args.num_class = len(self.train_data.class_names)
        self.args.pred_len = 0

        self.device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
        self.model = self._build_model().to(self.device)
        self.args.shapelet_len_resolved = ",".join(str(v) for v in self.model.shapelet_len)
        self.args.num_shapelet_resolved = ",".join(str(v) for v in self.model.num_shapelet_per_scale)

        self.lambda_sbm = float(_get(args, "lambda_sbm", 1.0))
        self.lambda_occ = float(_get(args, "lambda_occ", 1.0))
        self.lambda_merged = float(_get(args, "lambda_merged", 1.0))
        self.lambda_inception = float(_get(args, "lambda_inception", 1.0))
        self.lambda_final = float(_get(args, "lambda_final", 1.0))

        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.args.lr)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=max(1, self.args.train_epochs)
        )
        self.epoch_stop = 0

        fusion_tag = self.args.fusion_mode if self.args.model_use_occurrence else "sbm"
        self.checkpoint_dir = (
            Path(self.args.output_dir) / "checkpoints" / self.args.dataset /
            (
                f"{self.args.model}_seed-{self.args.seed}"
                f"_fusion-{fusion_tag}"
                f"_k-{self.args.num_shapelet_resolved.replace(',', '-')}"
                f"_len-{self.args.scale_shapelet_len.replace(',', '-')}"
                f"_div-{self.args.lambda_div}_reg-{self.args.lambda_reg}"
                f"_locc-{self.lambda_occ}_alpha-{self.args.occurrence_alpha}"
                f"_eps-{self.args.epsilon}_dfunc-{self.args.distance_func}"
            )
        )
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

        self.test_sbm_accuracy = None
        self.test_occ_accuracy = None
        self.test_merged_accuracy = None
        self.test_inception_accuracy = None
        self.test_final_accuracy = None
        self.test_eta_mean = None
        self.test_alpha_mean = None
        self.test_eta_merged_mean = None
        self.test_inception_weight_merged_mean = None
        self.test_logits = None

    def _set_model_mode(self):
        """V7 只保留纯 SBM 与 Fixed-residual Occurrence 两种模式。"""
        name = self.args.model.upper()
        if name in {"SBMV7", "V7"}:
            self.args.model_use_occurrence = False
            self.args.model_use_tri_gini = False
        elif name in {"SBMV7_FIXED", "V7_FIXED"}:
            self.args.model_use_occurrence = True
            self.args.model_use_tri_gini = False
        elif name in {"V1005_TRI_GINI"}:
            self.args.model_use_occurrence = True
            self.args.model_use_tri_gini = True
        else:
            raise ValueError(f"Unknown model: {self.args.model}")
        self.args.fusion_mode = "tri_gini" if self.args.model_use_tri_gini else "fixed_residual"

    def _build_model(self):
        lengths = [float(v.strip()) for v in self.args.scale_shapelet_len.split(",") if v.strip()]
        if self.args.num_shapelet_per_scale:
            nums = [int(v.strip()) for v in self.args.num_shapelet_per_scale.split(",") if v.strip()]
            if len(nums) != len(lengths):
                raise ValueError("--num_shapelet_per_scale must match --scale_shapelet_len")
        else:
            nums = [self.args.num_shapelet] * len(lengths)

        model = self.model_dict[self.args.model](self.args, nums, lengths)
        if self.args.multi_gpu and torch.cuda.device_count() > 1:
            model = torch.nn.DataParallel(model)
        return model

    def print_args(self):
        for key in sorted(vars(self.args)):
            print(f"{key}: {getattr(self.args, key)}")

    def _autocast_enabled(self):
        return self.args.amp and self.device.type == "cuda"

    def _classification_loss(self, model_info, label):
        sbm_ce = F.cross_entropy(model_info.sbm_logits, label)
        occ_ce = F.cross_entropy(model_info.occurrence_logits, label) if self.args.model_use_occurrence else sbm_ce.new_tensor(0.0)
        merged_ce = (
            F.cross_entropy(model_info.merged_logits, label)
            if self.args.model_use_tri_gini else sbm_ce.new_tensor(0.0)
        )
        inception_ce = (
            F.cross_entropy(model_info.inception_logits, label)
            if self.args.model_use_tri_gini else sbm_ce.new_tensor(0.0)
        )
        final_ce = F.cross_entropy(model_info.final_logits, label)
        if self.args.model_use_tri_gini:
            cls_loss = (
                self.lambda_sbm * sbm_ce +
                self.lambda_occ * occ_ce +
                self.lambda_merged * merged_ce +
                self.lambda_inception * inception_ce +
                self.lambda_final * final_ce
            )
        elif self.args.model_use_occurrence:
            cls_loss = self.lambda_sbm * sbm_ce + self.lambda_occ * occ_ce + self.lambda_final * final_ce
        else:
            cls_loss = self.lambda_sbm * sbm_ce
        return cls_loss, sbm_ce, occ_ce, merged_ce, inception_ce, final_ce

    def train(self):
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)
        time_start = time.time()
        train_step = 0
        self.optimizer.zero_grad()

        for epoch in range(self.args.train_epochs):
            self.model.train()
            losses, sbm_ces, occ_ces, merged_ces, inception_ces = [], [], [], [], []
            final_ces, aux_losses = [], []

            for batch_x, label, padding_mask in self.train_loader:
                del padding_mask
                train_step += 1
                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)

                with torch.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16,
                    enabled=self._autocast_enabled(),
                ):
                    _, info = self.model(batch_x)
                    (
                        cls_loss,
                        sbm_ce,
                        occ_ce,
                        merged_ce,
                        inception_ce,
                        final_ce,
                    ) = self._classification_loss(info, label)
                    aux_loss = info.loss.mean()
                    loss = cls_loss + aux_loss

                backward_loss = loss / max(1, self.args.gradient_accumulation_steps)
                backward_loss.backward()

                if train_step % self.args.gradient_accumulation_steps == 0:
                    if self.args.gradient_clip > 0:
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.args.gradient_clip)
                    self.optimizer.step()
                    if self.args.pos_weight:
                        base = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
                        base.step()
                    self.optimizer.zero_grad()

                losses.append(float(loss.detach().cpu()))
                sbm_ces.append(float(sbm_ce.detach().cpu()))
                occ_ces.append(float(occ_ce.detach().cpu()))
                merged_ces.append(float(merged_ce.detach().cpu()))
                inception_ces.append(float(inception_ce.detach().cpu()))
                final_ces.append(float(final_ce.detach().cpu()))
                aux_losses.append(float(aux_loss.detach().cpu()))

            if self.args.lr_decay:
                self.scheduler.step()

            val_metrics = self.validation()
            time_remain = (time.time() - time_start) * (self.args.train_epochs - epoch - 1) / max(1, epoch + 1)

            if (epoch + 1) % self.args.log_interval == 0 or epoch == 0:
                tri_loss_text = ""
                tri_acc_text = ""
                if self.args.model_use_tri_gini:
                    tri_loss_text = (
                        f"Merged CE {np.mean(merged_ces):.4f} | "
                        f"Inc CE {np.mean(inception_ces):.4f} | "
                    )
                    tri_acc_text = (
                        f"Val Merged {val_metrics['merged_acc']:.4f} | "
                        f"Val Inc {val_metrics['inception_acc']:.4f} | "
                    )
                print(
                    f"Epoch {epoch + 1}/{self.args.train_epochs} | "
                    f"Loss {np.mean(losses):.4f} | SBM CE {np.mean(sbm_ces):.4f} | "
                    f"Occ CE {np.mean(occ_ces):.4f} | {tri_loss_text}"
                    f"Final CE {np.mean(final_ces):.4f} | Reg {np.mean(aux_losses):.6f} | "
                    f"Val SBM {val_metrics['sbm_acc']:.4f} | Val Occ {val_metrics['occ_acc']:.4f} | "
                    f"{tri_acc_text}Val Final {val_metrics['final_acc']:.4f} | "
                    f"Gini {val_metrics['eta_mean']:.3f} | Fusion {val_metrics['alpha_mean']:.3f} | "
                    f"Time Remain {convert_to_hms(time_remain)}"
                )

            if epoch + 1 >= self.args.min_epochs:
                early_stopping(val_metrics["final_acc"], self.model, self.checkpoint_dir)
            self.epoch_stop = epoch + 1
            if early_stopping.early_stop:
                print("Early stopping")
                break
            sys.stdout.flush()

        best_model_path = self.checkpoint_dir / "checkpoint.pth"
        self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
        return self.model

    def validation(self):
        self.model.eval()
        buffer = {
            "loss": [], "sbm": [], "occ": [], "merged": [], "inception": [],
            "final": [], "y": [], "eta": [], "alpha": [],
            "eta_merged": [], "inception_weight_merged": [],
        }

        with torch.no_grad():
            for batch_x, label, padding_mask in self.val_loader:
                del padding_mask
                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16,
                    enabled=self._autocast_enabled(),
                ):
                    _, info = self.model(batch_x)
                    cls_loss, _, _, _, _, _ = self._classification_loss(info, label)
                    loss = cls_loss + info.loss.mean()

                self._append_eval_buffer(buffer, info, label, loss)

        y = torch.cat(buffer["y"]).flatten()
        sbm_y = torch.cat(buffer["sbm"]).argmax(dim=-1)
        occ_y = torch.cat(buffer["occ"]).argmax(dim=-1)
        merged_y = torch.cat(buffer["merged"]).argmax(dim=-1) if self.args.model_use_tri_gini else None
        inception_y = torch.cat(buffer["inception"]).argmax(dim=-1) if self.args.model_use_tri_gini else None
        final_y = torch.cat(buffer["final"]).argmax(dim=-1)
        sbm_acc = accuracy_score(y.numpy(), sbm_y.numpy())
        occ_acc = accuracy_score(y.numpy(), occ_y.numpy()) if self.args.model_use_occurrence else float("nan")
        merged_acc = accuracy_score(y.numpy(), merged_y.numpy()) if self.args.model_use_tri_gini else float("nan")
        inception_acc = accuracy_score(y.numpy(), inception_y.numpy()) if self.args.model_use_tri_gini else float("nan")
        final_acc = accuracy_score(y.numpy(), final_y.numpy())
        return {
            "loss": torch.cat(buffer["loss"]).mean().item(),
            "sbm_acc": sbm_acc,
            "occ_acc": occ_acc,
            "merged_acc": merged_acc,
            "inception_acc": inception_acc,
            "final_acc": final_acc,
            "eta_mean": torch.cat(buffer["eta"]).mean().item(),
            "alpha_mean": torch.cat(buffer["alpha"]).mean().item(),
            "eta_merged_mean": torch.cat(buffer["eta_merged"]).mean().item(),
            "inception_weight_merged_mean": torch.cat(buffer["inception_weight_merged"]).mean().item(),
        }

    def _append_eval_buffer(self, buffer, info, label, loss):
        buffer["loss"].append(loss.detach().cpu().reshape(1))
        buffer["y"].append(label.detach().cpu())
        buffer["sbm"].append(info.sbm_logits.detach().cpu())
        buffer["occ"].append(info.occurrence_logits.detach().cpu())
        buffer["final"].append(info.final_logits.detach().cpu())
        buffer["eta"].append(info.gini_eta.detach().cpu())
        buffer["alpha"].append(info.fusion_alpha.detach().cpu())

        if self.args.model_use_tri_gini:
            buffer["merged"].append(info.merged_logits.detach().cpu())
            buffer["inception"].append(info.inception_logits.detach().cpu())
            buffer["eta_merged"].append(info.eta_merged.detach().cpu())
            buffer["inception_weight_merged"].append(info.inception_weight_merged.detach().cpu())
        else:
            zero_logits = torch.zeros_like(info.final_logits.detach().cpu())
            zero_gate = torch.zeros_like(info.gini_eta.detach().cpu())
            buffer["merged"].append(zero_logits)
            buffer["inception"].append(zero_logits)
            buffer["eta_merged"].append(info.gini_eta.detach().cpu())
            buffer["inception_weight_merged"].append(zero_gate)

    def test(self, save=True, result_dir=None):
        self.model.eval()
        buffer = {
            "x": [], "y": [], "sbm": [], "occ": [], "merged": [], "inception": [],
            "final": [], "p": [], "d": [], "loss": [], "eta": [], "alpha": [],
            "eta_merged": [], "inception_weight_merged": [],
        }

        with torch.no_grad():
            for batch_x, label, padding_mask in self.test_loader:
                del padding_mask
                batch_x = batch_x.float().to(self.device)
                label = label.long().squeeze(-1).to(self.device)
                with torch.autocast(
                    device_type=self.device.type, dtype=torch.bfloat16,
                    enabled=self._autocast_enabled(),
                ):
                    _, info = self.model(batch_x)
                    cls_loss, _, _, _, _, _ = self._classification_loss(info, label)
                    loss = cls_loss + info.loss.mean()

                buffer["x"].append(batch_x.detach().cpu())
                buffer["p"].append(info.p.detach().cpu())
                buffer["d"].append(info.d.detach().cpu())
                self._append_eval_buffer(buffer, info, label, loss)

        y = torch.cat(buffer["y"]).flatten()
        sbm_logits = torch.cat(buffer["sbm"])
        occ_logits = torch.cat(buffer["occ"])
        merged_logits = torch.cat(buffer["merged"])
        inception_logits = torch.cat(buffer["inception"])
        final_logits = torch.cat(buffer["final"])
        sbm_pred = sbm_logits.argmax(dim=-1)
        occ_pred = occ_logits.argmax(dim=-1)
        merged_pred = merged_logits.argmax(dim=-1)
        inception_pred = inception_logits.argmax(dim=-1)
        final_pred = final_logits.argmax(dim=-1)

        self.test_sbm_accuracy = accuracy_score(y.numpy(), sbm_pred.numpy())
        self.test_occ_accuracy = accuracy_score(y.numpy(), occ_pred.numpy()) if self.args.model_use_occurrence else float("nan")
        self.test_merged_accuracy = accuracy_score(y.numpy(), merged_pred.numpy()) if self.args.model_use_tri_gini else float("nan")
        self.test_inception_accuracy = accuracy_score(y.numpy(), inception_pred.numpy()) if self.args.model_use_tri_gini else float("nan")
        self.test_final_accuracy = accuracy_score(y.numpy(), final_pred.numpy())
        self.test_eta_mean = torch.cat(buffer["eta"]).mean().item()
        self.test_alpha_mean = torch.cat(buffer["alpha"]).mean().item()
        self.test_eta_merged_mean = torch.cat(buffer["eta_merged"]).mean().item()
        self.test_inception_weight_merged_mean = torch.cat(buffer["inception_weight_merged"]).mean().item()
        self.test_logits = {
            "sbm": sbm_logits.cpu(),
            "occurrence": occ_logits.cpu(),
            "merged": merged_logits.cpu() if self.args.model_use_tri_gini else None,
            "inception": inception_logits.cpu() if self.args.model_use_tri_gini else None,
            "final": final_logits.cpu(),
        }

        base = self.model.module if isinstance(self.model, torch.nn.DataParallel) else self.model
        result = ClassificationResult(
            x_data=torch.cat(buffer["x"]),
            trues=y,
            preds=final_pred.cpu(),
            shapelet_preds=sbm_logits.cpu(),
            p=torch.cat(buffer["p"]),
            d=torch.cat(buffer["d"]),
            w=base.output_layer.weight.detach().cpu(),
            shapelets=base.get_shapelets(),
            loss=torch.cat(buffer["loss"]).mean().item(),
            accuracy=self.test_final_accuracy,
        )

        if save:
            self._save_results(result, result_dir)
        return result.loss, result

    def _save_results(self, result, result_dir=None):
        current_time = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
        pkl_path = self.checkpoint_dir / "test_results.pkl"
        with open(pkl_path, "wb") as f:
            pickle.dump({
                "result": result,
                "sbm_logits": self.test_logits["sbm"],
                "occurrence_logits": self.test_logits["occurrence"],
                "merged_logits": self.test_logits["merged"],
                "inception_logits": self.test_logits["inception"],
                "final_logits": self.test_logits["final"],
                "sbm_accuracy": self.test_sbm_accuracy,
                "occ_accuracy": self.test_occ_accuracy,
                "merged_accuracy": self.test_merged_accuracy,
                "inception_accuracy": self.test_inception_accuracy,
                "final_accuracy": self.test_final_accuracy,
                "gini_eta_mean": self.test_eta_mean,
                "fusion_alpha_mean": self.test_alpha_mean,
                "eta_merged_mean": self.test_eta_merged_mean,
                "inception_weight_merged_mean": self.test_inception_weight_merged_mean,
                "lambda_occ": self.lambda_occ,
                "lambda_merged": self.lambda_merged,
                "lambda_inception": self.lambda_inception,
                "occurrence_alpha": self.args.occurrence_alpha,
            }, f)

        result_dir = Path(result_dir) if result_dir is not None else Path(self.args.output_dir) / "result"
        result_dir.mkdir(parents=True, exist_ok=True)

        summary = {
            "model": [self.args.model],
            "dataset": [self.args.dataset],
            "seed": [self.args.seed],
            "fusion_mode": [self.args.fusion_mode if self.args.model_use_occurrence else "sbm"],
            "shapelet_len": [self.args.scale_shapelet_len],
            "shapelet_len_resolved": [self.args.shapelet_len_resolved],
            "num_shapelet": [self.args.num_shapelet],
            "num_shapelet_per_scale": [self.args.num_shapelet_resolved],
            "epsilon": [self.args.epsilon],
            "distance_func": [self.args.distance_func],
            "lambda_reg": [self.args.lambda_reg],
            "lambda_div": [self.args.lambda_div],
            "lambda_sbm": [self.lambda_sbm],
            "lambda_occ": [self.lambda_occ],
            "lambda_merged": [self.lambda_merged],
            "lambda_inception": [self.lambda_inception],
            "lambda_final": [self.lambda_final],
            "occurrence_alpha": [self.args.occurrence_alpha],
            "lr": [self.args.lr],
            "train_epochs": [self.args.train_epochs],
            "sbm_accuracy": [self.test_sbm_accuracy],
            "occ_accuracy": [self.test_occ_accuracy],
            "merged_accuracy": [self.test_merged_accuracy],
            "inception_accuracy": [self.test_inception_accuracy],
            "test_accuracy": [self.test_final_accuracy],
            "test_loss": [result.loss],
            "gini_eta_mean": [self.test_eta_mean],
            "fusion_alpha_mean": [self.test_alpha_mean],
            "eta_merged_mean": [self.test_eta_merged_mean],
            "inception_weight_merged_mean": [self.test_inception_weight_merged_mean],
            "epoch_stop": [self.epoch_stop],
            "shapelet_score": [compute_shapelet_score(result.d, result.w, result.preds, result.trues)],
            "w_count_1": [(result.w.abs() > 1).float().sum().item()],
            "w_ratio_1": [(result.w.abs() > 1).float().mean().item()],
            "w_count_0.5": [(result.w.abs() > 0.5).float().sum().item()],
            "w_ratio_0.5": [(result.w.abs() > 0.5).float().mean().item()],
            "w_count_0.1": [(result.w.abs() > 0.1).float().sum().item()],
            "w_ratio_0.1": [(result.w.abs() > 0.1).float().mean().item()],
            "w_max": [result.w.abs().max().item()],
            "w_gini_clip": [gini_coefficient(np.clip(result.w.numpy(), 0, None))],
            "w_gini_abs": [gini_coefficient(np.abs(result.w.numpy()))],
        }
        summary_df = pd.DataFrame(summary)
        csv_path = result_dir / f"{self.args.dataset}-{self.args.seed}-{self.args.model}-{current_time}.csv"
        summary_df.to_csv(csv_path, index=False)
        all_csv = result_dir / "all_results.csv"
        summary_df.to_csv(all_csv, mode="a", header=not all_csv.exists(), index=False)

        print(f"Test pickle saved at: {pkl_path}")
        print(f"Test summary saved at: {csv_path}")
