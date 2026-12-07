import torch
import wandb
import numpy as np
import torch.nn as nn
import json


class WandbLinkLogger:
    def __init__(self, run_type, args, save_result_path, logger):
        if run_type == "run":
            self.run_wandb = wandb.init(
                config=vars(args),
                project="AdaTPNet",
                entity=None,
                tags=[run_type],
                reinit=True,
                name=(
                    f"{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}"
                    if not hasattr(args, "load_model_name")
                    else f"{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_seed{args.seed}"
                ),
            )
        elif run_type == "summary":
            self.run_wandb = wandb.init(
                config=vars(args),
                project="AdaTPNet",
                entity=None,
                tags=[run_type],
                reinit=True,
                name=(
                    f"{args.prefix}_link_{args.dataset_name}_{args.model_name}_summary"
                    if not hasattr(args, "load_model_name")
                    else f"{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_summary"
                ),
            )
        elif run_type == "eval_run":
            self.run_wandb = wandb.init(
                config=vars(args),
                project="AdaTPNet",
                entity=None,
                tags=[run_type],
                reinit=True,
                name=(
                    f"[eval]_{args.prefix}_link_{args.dataset_name}_{args.model_name}_seed{args.seed}"
                    if not hasattr(args, "load_model_name")
                    else f"[eval]_{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_seed{args.seed}"
                ),
            )
        elif run_type == "eval_summary":
            self.run_wandb = wandb.init(
                config=vars(args),
                project="AdaTPNet",
                entity=None,
                tags=[run_type],
                reinit=True,
                name=(
                    f"[eval]_{args.prefix}_link_{args.dataset_name}_{args.model_name}_summary"
                    if not hasattr(args, "load_model_name")
                    else f"[eval]_{args.prefix}_link_{args.load_model_name}_{args.dataset_name}_{args.model_name}_summary"
                ),
            )
        else:
            raise ValueError("Not Implemented Run Type")

        self.save_result_path = save_result_path
        self.run_type = run_type
        self.logger = logger

    def watch(self, model: nn.Module):
        self.run_wandb.watch(model, log="gradients", log_freq=100)

    def convert_metric_list_to_metric(self, metrics):
        return {
            key: np.mean([metric[key] for metric in metrics]).item()
            for key in metrics[0]
        }

    def standarlize_results(self, metric, loss):
        """
        :param losses: a list of batch losses
        @param metrics:, a list of dicts, where each dict record a batch result
        and is in the form of {'metric_1':value_1,'metric_2':value_2,...,'metric_n':value_n}
        """
        results_dict = {}
        results_dict["loss"] = loss
        for metric_name in metric:
            results_dict[metric_name.upper()] = metric[metric_name]
        return results_dict

    def log_epoch(
        self,
        raw_train_losses,
        raw_train_metrics,
        raw_val_losses,
        raw_val_metrics,
        epoch,
    ):
        train_loss = np.mean(raw_train_losses).item()
        train_metrics = self.convert_metric_list_to_metric(raw_train_metrics)
        val_loss = np.mean(raw_val_losses).item()
        val_metrics = self.convert_metric_list_to_metric(raw_val_metrics)
        result_dict = {
            "train": {**train_metrics, "loss": train_loss},
            "val": {**val_metrics, "loss": val_loss},
        }
        self.run_wandb.log(result_dict, step=epoch)

        # logger output
        self.logger.info(f"Epoch: {epoch + 1}, train loss: {train_loss:.4f}")
        for metric_name in train_metrics:
            self.logger.info(f"train {metric_name}, {train_metrics[metric_name]:.4f}")
        self.logger.info(f"validate loss: {val_loss:.4f}")
        for metric_name in val_metrics:
            self.logger.info(f"validate {metric_name}, {val_metrics[metric_name]:.4f}")

        return train_metrics, val_metrics

    def log_run(
        self,
        raw_val_losses,
        raw_val_metrics,
        raw_test_losses,
        raw_test_metrics,
        time_cost,
        memory_cost,
        run,
    ):
        val_loss = np.mean(raw_val_losses).item()
        val_metrics = self.convert_metric_list_to_metric(raw_val_metrics)
        test_loss = np.mean(raw_test_losses).item()
        test_metrics = self.convert_metric_list_to_metric(raw_test_metrics)
        result_dict = self.standarlize_results(metric=test_metrics, loss=test_loss)
        val_result_dict = self.standarlize_results(metric=val_metrics, loss=val_loss)
        # add a prefix for results on validating set
        result_dict.update({"v" + x: y for x, y in val_result_dict.items()})
        self.run_wandb.summary.update(result_dict)

        # output
        self.logger.info(f"validate loss: {val_loss:.4f}")
        for metric_name in val_metrics:
            self.logger.info(f"validate {metric_name}, {val_metrics[metric_name]:.4f}")

        self.logger.info(f"test loss: {test_loss:.4f}")
        for metric_name in test_metrics:
            self.logger.info(f"test {metric_name}, {test_metrics[metric_name]:.4f}")

        self.logger.info(
            f"Run {run + 1} cost {time_cost:.2f} seconds. Maximum GPU memory usage is {memory_cost / 1024 / 1024:.0f} MB"
        )

        # save model result only when training
        if self.run_type == "run":
            result_json = {
                "validate metrics": val_metrics,
                "test metrics": test_metrics,
            }
            result_json = json.dumps(result_json, indent=4)

            with open(self.save_result_path, "w") as file:
                file.write(result_json)

        return val_metrics, test_metrics

    def configurate_log_run(
        self,
        raw_small_val_losses,
        raw_small_val_metrics,
        raw_val_losses,
        raw_val_metrics,
        raw_test_losses,
        raw_test_metrics,
        time_cost,
        memory_cost,
        run,
    ):
        # test dict
        test_loss = np.mean(raw_test_losses).item()
        test_metrics = self.convert_metric_list_to_metric(raw_test_metrics)
        result_dict = self.standarlize_results(metric=test_metrics, loss=test_loss)
        # small val dict
        small_val_loss = np.mean(raw_small_val_losses).item()
        small_val_metrics = self.convert_metric_list_to_metric(raw_small_val_metrics)
        small_val_result_dict = self.standarlize_results(
            metric=small_val_metrics, loss=small_val_loss
        )
        # val dict
        val_loss = np.mean(raw_val_losses).item()
        val_metrics = self.convert_metric_list_to_metric(raw_val_metrics)
        val_result_dict = self.standarlize_results(metric=val_metrics, loss=val_loss)
        # add a prefix for results on validating set
        result_dict.update({"v" + x: y for x, y in val_result_dict.items()})
        result_dict.update({"vS" + x: y for x, y in small_val_result_dict.items()})
        self.run_wandb.summary.update(result_dict)

        # log
        self.logger.info(f"small validate loss: {small_val_loss:.4f}")
        for metric_name in small_val_metrics.keys():
            self.logger.info(
                f"small validate {metric_name}, {small_val_metrics[metric_name]:.4f}"
            )
        self.logger.info(f"validate loss: {val_loss:.4f}")
        for metric_name in val_metrics.keys():
            self.logger.info(f"validate {metric_name}, {val_metrics[metric_name]:.4f}")
        self.logger.info(f"test loss: {test_loss:.4f}")
        for metric_name in test_metrics.keys():
            self.logger.info(f"test {metric_name}, {test_metrics[metric_name]:.4f}")
        self.logger.info(
            f"Run {run + 1} cost {time_cost:.2f} seconds. Maximum GPU memory usage is {memory_cost / 1024 / 1024:.0f} MB"
        )
        # merge small val metrics into val metrics
        val_metrics.update(
            {f"s{key}": small_val_metrics[key] for key in small_val_metrics}
        )

        # save model result only when training
        if self.run_type == "run":
            result_json = {
                "validate metrics": val_metrics,
                "test metrics": test_metrics,
            }
            result_json = json.dumps(result_json, indent=4)

            with open(self.save_result_path, "w") as file:
                file.write(result_json)

        return val_metrics, test_metrics

    def log_run_with_dict(self, val_losses, val_metric, test_losses, test_metric):
        val_metric = {"v" + x.upper(): y for x, y in val_metric.items()}
        val_metric["vloss"] = np.mean(val_losses)
        test_metric = {x.upper(): y for x, y in test_metric.items()}
        test_metric["loss"] = np.mean(test_losses)
        self.run_wandb.summary.update({**val_metric, **test_metric})

    def log_final(self, raw_val_metrics, raw_test_metrics, tot_run):
        def standarlize_final_results(metrics):
            metric_dict = {}
            for metric_name in metrics[0].keys():
                metric_value_list = [x[metric_name] for x in metrics]
                metric_dict[metric_name.upper()] = np.mean(metric_value_list)
                metric_dict[metric_name.upper() + "_std"] = np.std(
                    metric_value_list, ddof=1
                )
            return metric_dict

        result_dict = standarlize_final_results(metrics=raw_test_metrics)
        val_result_dict = standarlize_final_results(metrics=raw_val_metrics)
        # add a prefix for results on validating set
        result_dict.update({"v" + x: y for x, y in val_result_dict.items()})
        self.run_wandb.summary.update(result_dict)

        # output
        self.logger.info(f"-----------metrics over {tot_run} runs-----------")
        for metric_name in raw_test_metrics[0]:
            self.logger.info(
                f"average validate {metric_name}, {np.mean([val_metric_single_run[metric_name] for val_metric_single_run in raw_val_metrics]):.4f} "
                f"± {np.std([val_metric_single_run[metric_name] for val_metric_single_run in raw_val_metrics], ddof=1):.4f}"
            )
            self.logger.info(
                f"average test {metric_name}, {np.mean([test_metric_single_run[metric_name] for test_metric_single_run in raw_test_metrics]):.4f} "
                f"± {np.std([test_metric_single_run[metric_name] for test_metric_single_run in raw_test_metrics], ddof=1):.4f}"
            )

    def finish(self):
        self.run_wandb.finish()


class LossFunction:
    def __init__(self, loss_type):
        self.loss_type = loss_type

    def forward(self, positive_logits, negative_logits):
        if self.loss_type == "pointwise":
            predicts = torch.cat([positive_logits, negative_logits])
            labels = torch.cat(
                [torch.ones_like(positive_logits), torch.zeros_like(negative_logits)]
            )
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                input=predicts, target=labels
            )
        elif self.loss_type == "listwise":
            neg_per_edge = len(negative_logits) // len(positive_logits)
            assert neg_per_edge * len(positive_logits) == len(negative_logits)
            logits = torch.cat(
                [positive_logits[:, None], negative_logits.reshape(-1, neg_per_edge)],
                dim=1,
            )
            labels = torch.zeros_like(positive_logits).to(dtype=torch.long)
            loss = torch.nn.functional.cross_entropy(input=logits, target=labels)
        else:
            raise ValueError("Not Implemented Loss Type")
        return loss
