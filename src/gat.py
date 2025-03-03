import torch
from torch_geometric.nn.conv import GATv2Conv
from torch_geometric.nn import (
    MaxAggregation,
    MeanAggregation,
    MultiAggregation,
    SoftmaxAggregation,
)
import torch.nn.functional as F
from torch_geometric.nn.norm import InstanceNorm


def actf2str(func):
    if func == F.relu:
        return "relu"
    if func == F.leaky_relu:
        return "leaky_relu"
    if func == F.elu:
        return "elu"


def str2actf(func):
    if func == "relu":
        return F.relu
    if func == "leaky_relu":
        return F.leaky_relu
    if func == "elu":
        return F.elu


class GATNetwork(torch.nn.Module):
    def __init__(
        self,
        config,
    ):
        super().__init__()
        self.gcn_activation = str2actf(config["model"]["gcn_activation"])
        self.fc_activation = str2actf(config["model"]["fc_activation"])

        self.task = config["task"]
        if self.task == "stage":
            self.output_dim = 4
        elif self.task == "survival":
            self.output_dim = 4

        self.kwargs = {
            "node_features": -1,
            "gcn_dims": config["model"]["gcn_dims"],
            "fc_dims": config["model"]["fc_dims"],
            "output_dim": self.output_dim,
            "n_heads": config["model"]["n_heads"],
            "gcn_activation": actf2str(self.gcn_activation),
            "fc_activation": actf2str(self.fc_activation),
            "gcn_drop": config["model"]["gcn_drop"],
            "drop0": config["model"]["drop0"],
            "drop1": config["model"]["drop1"],
            "instance_norm": config["model"]["instance_norm"],
            "task": config["task"],
            "pool_aggregation": config["model"]["pool_aggregation"],
        }
        self.gat_dims = config["model"]["gcn_dims"]
        self.fc_dims = config["model"]["fc_dims"]
        self.n_heads = config["model"]["n_heads"]
        self.gat_layers = []
        self.layer_norm_layers = []

        last_layer_dim = -1
        for d in config["model"]["gcn_dims"]:
            self.gat_layers.append(
                GATv2Conv(
                    last_layer_dim,
                    d // config["model"]["n_heads"],
                    config["model"]["n_heads"],
                    dropout=config["model"]["gcn_drop"],
                    add_self_loops=True,
                )
            )
            if config["model"]["instance_norm"]:
                self.layer_norm_layers.append(InstanceNorm(d))

        self.drop0 = torch.nn.Dropout(p=config["model"]["drop0"])
        self.drop1 = torch.nn.Dropout(p=config["model"]["drop1"])

        self.linear_layers = []
        for d in config["model"]["fc_dims"]:
            self.linear_layers.append(torch.nn.LazyLinear(d))

        # prediction layer
        self.linear_layers.append(torch.nn.LazyLinear(self.output_dim))

        self.gat_layers = torch.nn.ModuleList(self.gat_layers)
        self.layer_norm_layers = torch.nn.ModuleList(self.layer_norm_layers)
        self.linear_layers = torch.nn.ModuleList(self.linear_layers)

        if config["model"]["pool_aggregation"] == "mean":
            self.pool = MeanAggregation()
        elif config["model"]["pool_aggregation"] == "max":
            self.pool = MaxAggregation()
        elif config["model"]["pool_aggregation"] == "multi":
            self.pool = MultiAggregation(
                ["mean", "std", SoftmaxAggregation(learn=True)]
            )

    def forward(
        self, x, edge_index, edge_weight=None
    ):  # Todo: Edge weights as edge feature
        for i, layer in enumerate(self.gat_layers):
            x = layer(x, edge_index)
            x = self.gcn_activation(x)
            if len(self.layer_norm_layers) > 0:
                x = self.layer_norm_layers[i](x)

        x = self.drop0(x)
        x = self.pool(x, None)
        x = self.drop1(x)

        for i, layer in enumerate(self.linear_layers):
            x = layer(x)
            if i < len(self.linear_layers) - 1:
                x = self.fc_activation(x)
                x = self.drop1(x)

        if self.task == "stage":
            return {"pred": x}
        elif self.task == "survival":
            logits = x.unsqueeze(dim=0)
            y_hat = torch.argmax(logits, dim=1)
            hazards = torch.sigmoid(logits).squeeze(dim=0)
            S = torch.cumprod(1 - hazards, dim=1)
            return {
                "pred_ix": y_hat,
                "hazards": hazards,
                "S": S,
            }
