import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import GCNConv, global_mean_pool, global_max_pool


class SpatialGCN(nn.Module):
    """Two-layer spatial GCN with graph-level mean/max pooling."""

    def __init__(self, input_dim: int = 310, hidden_dim: int = 64, dropout: float = 0.4):
        super().__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.dropout = dropout
        self.classifier = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        graph_mean = global_mean_pool(x, batch)
        graph_max = global_max_pool(x, batch)
        graph_embedding = torch.cat([graph_mean, graph_max], dim=1)
        return self.classifier(graph_embedding).view(-1)