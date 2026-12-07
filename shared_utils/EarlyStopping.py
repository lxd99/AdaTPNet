import torch
import torch.nn as nn
import logging
import argparse


class EarlyStopping(object):

    def __init__(
        self,
        patience: int,
        save_model_path: str,
        logger: logging.Logger,
        model_name: str = None,
    ):
        """
        Early stop strategy.
        :param patience: int, max patience
        :param save_model_path: str, save model folder
        :param logger: Logger
        :param model_name: str, model name
        """
        self.patience = patience
        self.counter = 0
        self.best_metrics = {}
        self.best_epoch = 0
        self.early_stop = False
        self.logger = logger
        self.save_model_path = save_model_path
        self.model_name = model_name

    def step(
        self, metrics: list, model: nn.Module, args: argparse.Namespace, epoch: int
    ):
        """
        execute the early stop strategy for each evaluation process
        :param metrics: list, list of metrics, each element is a tuple (str, float, boolean) -> (metric_name, metric_value, whether higher means better)
        :param model: nn.Module
        :param args: argparse.Namespace
        :return:
        """
        metrics_compare_results = []
        for metric_tuple in metrics:
            metric_name, metric_value, higher_better = (
                metric_tuple[0],
                metric_tuple[1],
                metric_tuple[2],
            )

            if higher_better:
                if self.best_metrics.get(
                    metric_name
                ) is None or metric_value > self.best_metrics.get(metric_name):
                    metrics_compare_results.append(True)
                else:
                    metrics_compare_results.append(False)
            else:
                if self.best_metrics.get(
                    metric_name
                ) is None or metric_value < self.best_metrics.get(metric_name):
                    metrics_compare_results.append(True)
                else:
                    metrics_compare_results.append(False)
        # all the computed metrics are better than the best metrics
        if torch.all(torch.tensor(metrics_compare_results)):
            for metric_tuple in metrics:
                metric_name, metric_value = metric_tuple[0], metric_tuple[1]
                self.best_metrics[metric_name] = metric_value
            self.save_checkpoint(model, args)
            self.counter = 0
            self.best_epoch = epoch
        # metrics are not better at the epoch
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def weighted_step(
        self,
        metric_value: float,
        model: nn.Module,
        args: argparse.Namespace,
        epoch: int,
    ):
        # all the computed metrics are better than the best metrics
        if (
            self.best_metrics.get("metric") is None
            or metric_value > self.best_metrics["metric"]
        ):
            self.best_metrics["metric"] = metric_value
            self.save_checkpoint(model, args)
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def threshold_step(
        self,
        select_metric_value: float,
        select_metric_threshold,
        metric_value,
        model: nn.Module,
        args: argparse.Namespace,
        epoch: int,
        save: bool = True,
    ):
        if (select_metric_value >= select_metric_threshold) and (
            self.best_metrics.get("metric") is None
            or metric_value > self.best_metrics["metric"]
        ):
            self.best_metrics["metric"] = metric_value
            if save:
                self.save_checkpoint(model, args)
            self.counter = 0
            self.best_epoch = epoch
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True

        return self.early_stop

    def save_checkpoint(self, model: nn.Module, args: argparse.Namespace):
        """
        :param model: nn.Module
        :param args:
        :return:
        """
        self.logger.info(f"save model {self.save_model_path}")
        save_object = {"model": model.state_dict(), "args": vars(args)}
        if self.model_name in ["JODIE", "DyRep", "TGN", "PINT"]:
            save_object["message"] = model[0].memory_bank.node_raw_messages
        torch.save(save_object, self.save_model_path)

    def load_checkpoint(self, model: nn.Module, map_location: str = None):
        """
        load model at self.save_model_path
        :param model: nn.Module
        :param map_location: str, how to remap the storage locations
        :return:
        """
        self.logger.info(f"load model {self.save_model_path}")
        save_object = torch.load(self.save_model_path, map_location=map_location)
        model.load_state_dict(save_object["model"])
        if self.model_name in ["JODIE", "DyRep", "TGN", "PINT"]:
            model[0].memory_bank.node_raw_messages = save_object["message"]

    def load_threshold_checkpoint(
        self, model: nn.Module, zero_lam_path: str, map_location: str = None
    ):
        if self.best_metrics.get("metric") is None and self.counter != 0:
            self.logger.info(
                f"Not model exceed the performance threshold, load zero_lam model"
            )
            save_object = torch.load(zero_lam_path, map_location=map_location)
        else:
            save_object = torch.load(self.save_model_path, map_location=map_location)
        
        model.load_state_dict(save_object["model"])
        if self.model_name in ["JODIE", "DyRep", "TGN", "PINT"]:
            model[0].memory_bank.node_raw_messages = save_object["message"]


class SoftConstraintSelector(object):
    """Keep the checkpoint maximizing ratio - mu * max(0, (threshold - metric) / scale).

    The zero-lambda selector is the initial candidate, so it is kept when no epoch scores higher.
    """

    def __init__(
        self,
        mu: float,
        threshold: float,
        scale: float,
        fallback_metric: float,
        fallback_ratio: float,
        save_model_path: str,
        logger: logging.Logger,
    ):
        self.mu = mu
        self.threshold = threshold
        self.scale = scale
        self.save_model_path = save_model_path
        self.logger = logger
        self.best_epoch = None
        self.best_score = self.score(fallback_metric, fallback_ratio)

    def score(self, metric_value: float, ratio: float):
        return ratio - self.mu * max(0.0, (self.threshold - metric_value) / self.scale)

    def step(self, metric_value: float, ratio: float, model: nn.Module, args, epoch: int):
        score = self.score(metric_value, ratio)
        if score > self.best_score:
            self.best_score = score
            self.best_epoch = epoch
            self.logger.info(f"save model {self.save_model_path} (soft score {score:.4f})")
            torch.save({"model": model.state_dict(), "args": vars(args)}, self.save_model_path)

    def load(self, model: nn.Module, zero_lam_path: str, map_location: str = None):
        if self.best_epoch is None:
            self.logger.info("No epoch beats the zero_lam selector under the soft constraint, load zero_lam model")
            save_object = torch.load(zero_lam_path, map_location=map_location)
        else:
            self.logger.info(f"Load the soft-constraint selection at epoch {self.best_epoch}")
            save_object = torch.load(self.save_model_path, map_location=map_location)
        model.load_state_dict(save_object["model"])
