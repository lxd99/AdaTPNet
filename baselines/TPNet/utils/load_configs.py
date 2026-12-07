import argparse
import sys
import torch
import distutils.util

def get_link_prediction_args(is_evaluation: bool = False):
    """
    get the args for the link prediction task
    :param is_evaluation: boolean, whether in the evaluation process
    :return:
    """
    # arguments
    parser = argparse.ArgumentParser("Interface for the link prediction task")
    parser.add_argument(
        "--prefix", type=str, help="prefix of the experiment", default="test"
    )
    parser.add_argument(
        "--dataset_name",
        type=str,
        help="dataset to be used",
        default="tgbl-wiki",
        choices=[
            "tgbl-wiki",
            "tgbl-review",
            "tgbl-coin",
            "tgbl-comment",
            "tgbl-flight",
        ],
    )
    parser.add_argument("--batch_size", type=int, default=200, help="batch size")
    parser.add_argument(
        "--model_name",
        type=str,
        default="TPNet",
        help="name of the model, note that EdgeBank is only applicable for evaluation",
        choices=["TPNet"],
    )
    parser.add_argument("--gpu", type=int, default=0, help="number of gpu to use")
    parser.add_argument(
        "--output_dim", type=int, default=172, help="dimension of the output embedding"
    )
    parser.add_argument(
        "--num_neighbors",
        type=int,
        default=20,
        help="number of neighbors to sample for each node",
    )
    parser.add_argument(
        "--sample_neighbor_strategy",
        type=str,
        default="recent",
        choices=["uniform", "recent", "time_interval_aware"],
        help="how to sample historical neighbors",
    )
    parser.add_argument(
        "--time_scaling_factor",
        default=1e-6,
        type=float,
        help="the hyperparameter that controls the sampling preference with time interval, "
        "a large time_scaling_factor tends to sample more on recent links, 0.0 corresponds to uniform sampling, "
        "it works when sample_neighbor_strategy == time_interval_aware",
    )
    parser.add_argument(
        "--num_layers", type=int, default=2, help="number of model layers"
    )
    parser.add_argument(
        "--time_feat_dim", type=int, default=100, help="dimension of the time embedding"
    )
    parser.add_argument(
        "--learning_rate", type=float, default=0.0001, help="learning rate"
    )
    parser.add_argument("--dropout", type=float, default=0.1, help="dropout rate")
    parser.add_argument("--num_epochs", type=int, default=100, help="number of epochs")
    parser.add_argument("--weight_decay", type=float, default=0.0, help="weight decay")
    parser.add_argument(
        "--patience", type=int, default=20, help="patience for early stopping"
    )
    parser.add_argument("--num_runs", type=int, default=3, help="number of runs")
    parser.add_argument(
        "--negative_sample_strategy",
        type=str,
        default="random",
        choices=["random", "historical", "inductive", "new_random"],
        help="strategy for the negative edge sampling",
    )
    parser.add_argument(
        "--load_best_configs",
        action="store_true",
        default=False,
        help="whether to load the best configurations",
    )
    parser.add_argument(
        "--train_neg_num",
        type=int,
        default=1,
        help="the number of negative edge per postive edge in training",
    )
    parser.add_argument(
        "--train_negative_sample_strategy",
        type=str,
        default="random",
        choices=["random", "historical", "inductive", "new_random"],
        help="strategy for the negative edge sampling",
    )
    parser.add_argument(
        "--train_loss_type",
        type=str,
        default="pointwise",
        choices=["pointwise", "listwise"],
        help="the loss function type of training",
    )
    parser.add_argument(
        "--use_random_projection",
        action="store_true",
        help="whether use the random projection",
    )
    parser.add_argument(
        "--rp_num_layer", type=int, default=2, help="the layer of random projection"
    )
    parser.add_argument(
        "--rp_time_decay_weight",
        type=float,
        default=0.000001,
        help="the first weight of the time decay",
    )
    parser.add_argument(
        "--rp_dim_factor",
        type=int,
        default=10,
        help="the dim factor of random feature w.r.t. the node num",
    )
    parser.add_argument(
        "--encode_not_rp", action="store_true", help="whether to user rpnet in encoder"
    )
    parser.add_argument(
        "--decode_not_rp",
        action="store_true",
        help="whether to user rpnet in link decoder",
    )
    parser.add_argument(
        "--rp_not_scale",
        action="store_true",
        help="whether to scale and relu for inner product of random projections",
    )
    parser.add_argument(
        "--not_encode",
        action="store_true",
        help="whether to user node embeddings in link predictor",
    )
    parser.add_argument(
        "--enforce_dim",
        type=int,
        default=-1,
        help="whether specific the dimension of random prjections",
    )
    parser.add_argument(
        "--rp_use_matrix",
        action="store_true",
        help="whether replace the random projection with temporal walk matrices",
    )
    parser.add_argument(
        "--not_embedding",
        action="store_true",
        help="whether to use the embedding model in TPNet",
    )
    parser.add_argument(
        "--load_prefix",
        type=str,
        default=None,
        help="prefix of the TPNet checkpoint to load (memory-head training; defaults to --prefix)",
    )
    parser.add_argument(
        "--run_ids",
        type=int,
        nargs="+",
        default=None,
        help="run only these seeds (memory-head training; defaults to range(num_runs))",
    )

    try:
        args = parser.parse_args()
        args.device = (
            f"cuda:{args.gpu}" if torch.cuda.is_available() and args.gpu >= 0 else "cpu"
        )
    except:
        parser.print_help()
        sys.exit()
    
    if args.load_best_configs:
        args.rp_num_layer = 2
        if args.use_random_projection:
            if args.dataset_name == "tgbl-review":
                args.rp_time_decay_weight = 0.0000001
            else:
                args.rp_time_decay_weight = 0.000001

    return args
