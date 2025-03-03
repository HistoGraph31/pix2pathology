import torch
import glob
import os
import torch.nn.functional as F
from torch import nn
import torch.utils
import numpy as np
from tqdm import tqdm
import argparse
import wandb
import yaml
from dataloading import (
    get_fold_ixs,
    get_paths_of_set,
    GraphWSIDataset,
    get_valid_samples,
)
from gat import GATNetwork
import random
from sklearn.metrics import (
    balanced_accuracy_score,
    cohen_kappa_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)
from utils import NLLSurvLoss
from sksurv.metrics import concordance_index_censored
from utils import find_model_name


def train(
    model,
    dataset,
    train_ix,
    val_ix,
    testset,
    config,
    model_kwargs,
    device=None,
    fold=None,
):
    torch.cuda.empty_cache()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"],
        betas=(0.9, 0.999),
        weight_decay=config["weight_decay"],
    )
    lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=config["epochs"]
    )
    if config["task"] == "stage":
        criterion = nn.CrossEntropyLoss()
    elif config["task"] == "survival":
        criterion = NLLSurvLoss()
    else:
        raise Exception("Unknown task: ", config["task"])
    prefix = ""
    if fold is not None:
        prefix = f"{fold}/"

    losses = []
    accuracies = []
    model.to(device)
    best_model_metric = 0.0
    if config["save_as"] is not None and config["save_as"] != "":
        model_name = f"{config['task']}_{config['feature_type']}"
    else:
        model_name = config["save_as"]
    if fold is not None:
        model_name += "_fold" + str(fold)
    model_name = find_model_name(model_name)

    wandb.config.update({f"{prefix}/model_name": model_name})
    for epoch in tqdm(range(config["epochs"])):
        model.train()
        epoch_loss = []
        correct = 0
        risk_scores = []
        censorships = []
        event_times = []
        counter = 0
        random.shuffle(train_ix)
        for sample_ix in train_ix:
            sample = dataset[sample_ix]
            x, edge_index, y = (
                sample["graph"].x,
                sample["graph"].edge_index,
                sample["y"],
            )
            x = dataset.add_noise(x)
            x, edge_index, y = (
                x.squeeze(dim=0).to(device),
                edge_index.squeeze(dim=0).to(device),
                y.unsqueeze(dim=0).to(device),
            )
            x = (x - dataset.standard_mean) / (dataset.standard_std + 1e-10)
            out = model(x, edge_index)

            if config["task"] == "stage":
                curr_loss = criterion(out["pred"], y)
                if torch.argmax(out["pred"]) == y:
                    correct += 1
            elif config["task"] == "survival":
                censorship = sample["censorship"].squeeze(dim=0).to(device)
                curr_loss = criterion(
                    hazards=out["hazards"], S=out["S"], Y=y, c=censorship
                )
                curr_risk = -torch.sum(out["S"], dim=1).detach().cpu().numpy()
                risk_scores.append(curr_risk)
                censorships.append(censorship.cpu().numpy())
                event_times.append(sample["event_time"].cpu().numpy())
            else:
                raise Exception("Unknown task ", config["task"])
            epoch_loss.append(curr_loss.item())
            counter += 1

            curr_loss.backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        lr_scheduler.step()

        losses.append(sum(epoch_loss) / counter)
        accuracies.append(correct / counter)
        if config["task"] == "survival":
            censorships = np.array(censorships)
            c_index = concordance_index_censored(
                (1 - censorships).astype(bool),
                event_times,
                np.squeeze(risk_scores, axis=-1),
                tied_tol=1e-8,
            )[0]
        else:
            c_index = 0.0
        wandb.log(
            {
                f"{prefix}train/loss": losses[-1],
                f"{prefix}train/acc": accuracies[-1],
                f"{prefix}train/c_index": c_index,
                f"{prefix}epoch": epoch,
            }
        )

        val_results = evaluate(
            model,
            dataset,
            val_ix,
            criterion,
            device,
            config,
            std_parameter=(dataset.standard_mean, dataset.standard_std),
        )
        wandb.log({f"{prefix}val/" + k: val_results[k] for k in val_results.keys()})
        if config["task"] == "stage":
            if val_results["auc"] >= 0.0:
                model_metric = val_results["auc"]
            else:
                model_metric = val_results["f1_macro"]
        elif config["task"] == "survival":
            model_metric = val_results["c_index"]
        if model_metric > best_model_metric:
            best_model_metric = model_metric
            additional_kwargs = {
                "feature_type": config["feature_type"],
                "normalize_input": config["normalize_input"],
                "task": config["task"],
                "model_type": config["model"].type,
            }
            torch.save(
                [additional_kwargs, model_kwargs, model.state_dict()],
                f"models/{model_name}.pth",
            )

    # Load best model and evaluate on test data
    model, _ = load_model(f"models/{model_name}.pth")
    test_results = evaluate(
        model,
        testset,
        list(range(len(testset))),
        criterion,
        device,
        config,
        std_parameter=(dataset.standard_mean, dataset.standard_std),
    )
    wandb_test_results = {
        f"{prefix}final_test/" + k: test_results[k] for k in test_results.keys()
    }
    wandb_test_results[f"{prefix}final_test/val_metric"] = best_model_metric
    wandb.log(wandb_test_results)

    return test_results


def evaluate(
    model,
    dataset,
    idx,
    criterion,
    device,
    config,
    std_parameter=(0.0, 1.0),
):
    model.eval()
    val_preds, val_labels, val_probs = [], [], []
    val_loss = 0.0
    risk_scores = []
    censorships = []
    event_times = []
    with torch.no_grad():
        for sample_ix in idx:
            sample = dataset[sample_ix]
            x, edge_index, y = (
                sample["graph"].x,
                sample["graph"].edge_index,
                sample["y"],
            )
            x, edge_index, y = (
                x.squeeze(dim=0).to(device),
                edge_index.squeeze(dim=0).to(device),
                y.unsqueeze(dim=0).to(device),
            )
            x = (x - std_parameter[0]) / (std_parameter[1] + 1e-10)

            logits = model(x, edge_index)
            if config["task"] == "stage":
                val_loss += criterion(logits["pred"], y).item()
                probs = F.softmax(logits["pred"], dim=1)
                val_probs.append(probs)
                preds = torch.argmax(logits["pred"], dim=1)
                val_preds.append(preds)
                val_labels.append(y)
            elif config["task"] == "survival":
                censorship = sample["censorship"].squeeze(dim=0).to(device)
                val_loss += criterion(
                    hazards=logits["hazards"],
                    S=logits["S"],
                    Y=y,
                    c=censorship,
                ).item()
                curr_risk = -torch.sum(logits["S"], dim=1).cpu().numpy()
                risk_scores.append(curr_risk)
                censorships.append(censorship.cpu().numpy())
                event_times.append(sample["event_time"].cpu().numpy())

    val_loss /= len(idx)
    if config["task"] == "stage":
        val_labels = torch.cat(val_labels).cpu().numpy()
        val_preds = torch.cat(val_preds).cpu().numpy()
        val_probs = torch.cat(val_probs).cpu().numpy()
        if dataset.n_classes == 2:
            if len(np.unique(val_labels)) != 2:
                val_auc = -1.0
                print("Invalid y_true, no auc score")
            else:
                val_auc = roc_auc_score(val_labels, val_probs[:, 1])
        else:
            try:
                val_auc = roc_auc_score(
                    val_labels,
                    val_probs,
                    average="macro",
                    multi_class="ovo",
                    labels=np.arange(
                        min(dataset.n_classes, len(np.unique(val_labels)))
                    ),
                )
            except:
                val_auc = -1
        val_macro_f1 = f1_score(val_labels, val_preds, average="macro")
        val_weighted_f1 = f1_score(val_labels, val_preds, average="weighted")
        val_acc = (val_preds == val_labels).mean()
        val_balanced_accuracy = balanced_accuracy_score(val_labels, val_preds)
        val_precision = precision_score(
            val_labels, val_preds, average="macro", zero_division=0.0
        )
        val_recall = recall_score(
            val_labels, val_preds, average="macro", zero_division=0.0
        )
        val_cohen_kappa = cohen_kappa_score(val_labels, val_preds)
    elif config["task"] == "survival":
        censorships = np.array(censorships)
        val_c_index = concordance_index_censored(
            (1 - censorships).astype(bool),
            event_times,
            np.squeeze(risk_scores, axis=-1),
            tied_tol=1e-8,
        )[0]

    if config["task"] == "stage":
        return {
            "loss": val_loss,
            "auc": val_auc,
            "f1_macro": val_macro_f1,
            "f1_weighted": val_weighted_f1,
            "acc": val_acc,
            "balanced_acc": val_balanced_accuracy,
            "precision": val_precision,
            "recall": val_recall,
            "cohen_kappa": val_cohen_kappa,
        }
    elif config["task"] == "survival":
        return {
            "loss": val_loss,
            "c_index": val_c_index,
        }
    return dict()


def load_model(path):
    [additional_kwargs, model_kwargs, state_dict] = torch.load(path, weights_only=True)

    config = {
        "model": {k: v for k, v in model_kwargs.items()},
        "node_features": model_kwargs["node_features"],
        "task": model_kwargs["task"],
    }
    if additional_kwargs["model_type"] == "gcn":
        model = SimpleGCN(config)
    elif additional_kwargs["model_type"] == "gat":
        model = GATNetwork(config)
    elif additional_kwargs["model_type"] == "sage":
        model = SAGENetwork(config)
    elif additional_kwargs["model_type"] == "resgcn":
        model = ResGCN(config)
    else:
        raise Exception(f"Invalid model type: {additional_kwargs['model_type']}")

    model.load_state_dict(state_dict)
    model.cuda()
    return model, additional_kwargs


def load_config(config_path):
    with open(config_path) as f:
        config = yaml.safe_load(f)
    return config


if __name__ == "__main__":
    FIXED_SEED = 3407  # https://arxiv.org/abs/2109.08203
    random.seed(FIXED_SEED)
    np.random.seed(FIXED_SEED)
    torch.manual_seed(FIXED_SEED)
    torch.cuda.manual_seed_all(FIXED_SEED)

    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--config", type=str)
    parser.add_argument("-s", "--sweep", action="store_true")
    args = parser.parse_args()
    if args.config is not None:
        config = load_config(args.config)
        run = wandb.init(project="mt", config=config)
    elif args.sweep:
        run = wandb.init(project="mt")
        config = {}
        config["lr"] = wandb.config.lr
        config["weight_decay"] = wandb.config.weight_decay
        config["epochs"] = wandb.config.epochs
        config["task"] = wandb.config.task
        config["feature_type"] = wandb.config.feature_type
        config["group_features"] = wandb.config.group_features
        config["label_csv"] = wandb.config.label_csv
        config["input_path"] = wandb.config.input_path
        config["save_as"] = wandb.config.save_as
        config["data_noise"] = wandb.config.data_noise
        config["group_similarity"] = getattr(wandb.config, "group_similarity", None)
        config["merge_strategy"] = getattr(wandb.config, "merge_strategy", "uniform")
        config["model"] = {}
        config["model"]["type"] = wandb.config.model
        config["model"]["gcn_dims"] = getattr(wandb.config, "gcn_dims", None)
        config["model"]["fc_activation"] = getattr(wandb.config, "fc_activation", None)
        config["model"]["gcn_activation"] = getattr(
            wandb.config, "gcn_activation", None
        )
        config["model"]["fc_dims"] = wandb.config.fc_dims
        config["model"]["drop0"] = wandb.config.drop0
        config["model"]["drop1"] = wandb.config.drop1
        config["model"]["pool_aggregation"] = wandb.config.pool_aggregation
        config["model"]["gcn_drop"] = getattr(wandb.config, "gcn_drop", None)
        config["model"]["n_heads"] = getattr(wandb.config, "n_heads", None)
    else:
        raise Exception("Either config has to be provided or --sweep be set")

    device = None
    if torch.cuda.is_available():
        device = torch.device("cuda")
    print(f"Device: {device}")

    if config["group_similarity"] < 1.0:
        all_required_feature_types = list(
            set(config["feature_type"] + config["group_features"])
        )
    else:
        all_required_feature_types = list(set(config["feature_type"]))

    paths = [
        p
        for p in glob.glob(os.path.join(config["input_path"], "*"))
        if get_valid_samples(p, features=all_required_feature_types)
    ]
    path_details = get_paths_of_set(paths, "train", config=config)
    dataset = GraphWSIDataset(
        path_details,
        config=config,
        noise=config["data_noise"],
        device=device,
    )
    test_path_details = get_paths_of_set(paths, "test", config=config)
    testset = GraphWSIDataset(
        test_path_details,
        config=config,
        noise=0.0,
        device=device,
    )

    model_metrics = {}
    fold = -1
    print("Loaded datasets")
    print(f"Train set size: {len(dataset)}\tTest set size: {len(testset)}")
    train_val_splits = get_fold_ixs(dataset.paths, config=config)
    for train_ix, test_ix in train_val_splits:
        fold += 1

        if config["model"]["type"] == "gat":
            model = GATNetwork(config=config)
        else:
            raise Exception(f"Invalid model name: {config['model']['type']}")

        model_kwargs = model.kwargs
        dataset.standardize(train_ix)

        result = train(
            model,
            dataset,
            train_ix,
            test_ix,
            testset,
            config,
            model_kwargs,
            device=device,
            fold=fold,
        )
        n_model_para = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Model has {n_model_para} learnable parameters")
        if fold == 0:
            wandb.config.update(
                {"model_parameter_count": n_model_para, "test_samples": len(testset)}
            )

        for key in result:
            if key not in model_metrics:
                model_metrics[key] = result[key]
            else:
                model_metrics[key] += result[key]

    avg_model_metrics = {}
    for key in model_metrics:
        avg_model_metrics[f"final/{key}"] = model_metrics[key] / 5
    wandb.log(avg_model_metrics)
