import torch
import torch.nn as nn


class LSTMModel(nn.Module):
    def __init__(self, input_dim, hidden_dim=30, layer_dim=2, output_dim=10, *, dropout=0.2, recurrent_dropout=0.2, dense_dim=15, ):
        super().__init__()
        if layer_dim < 1:
            raise ValueError("layer_dim must be at least 1")

        self.hidden_dim = hidden_dim
        self.layer_dim = layer_dim
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.recurrent_layers = nn.ModuleList(
            nn.LSTMCell(hidden_dim, hidden_dim) for _ in range(layer_dim - 1)
        )
        self.input_dropout = nn.Dropout(dropout)
        self.recurrent_dropout = nn.Dropout(recurrent_dropout)
        self.fc_hidden = nn.Linear(hidden_dim, dense_dim)
        self.relu = nn.ReLU()
        self.batch_norm = nn.BatchNorm1d(dense_dim, eps=1e-3, momentum=0.01)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(dense_dim, output_dim)

    def _run_recurrent_layer(self, layer, x, h, c):
        # Reuse each sample's dropout masks across the entire time window.
        input_mask = self.input_dropout(torch.ones_like(x[:, 0, :]))
        recurrent_mask = self.recurrent_dropout(torch.ones_like(h))
        outputs = []
        for step in x.unbind(dim=1):
            h, c = layer(step * input_mask, (h * recurrent_mask, c))
            outputs.append(h)
        return torch.stack(outputs, dim=1), h, c

    def forward(self, x, h0=None, c0=None):
        if h0 is None:
            h0 = x.new_zeros(self.layer_dim, x.size(0), self.hidden_dim)
        if c0 is None:
            c0 = x.new_zeros(self.layer_dim, x.size(0), self.hidden_dim)

        out, (h, c) = self.lstm(x, (h0[:1], c0[:1]))
        hidden_states = [h[0]]
        cell_states = [c[0]]
        for index, layer in enumerate(self.recurrent_layers, start=1):
            out, h, c = self._run_recurrent_layer(
                layer, out, h0[index], c0[index]
            )
            hidden_states.append(h)
            cell_states.append(c)

        out = self.relu(self.fc_hidden(out[:, -1, :]))
        out = self.dropout(self.batch_norm(out))
        out = self.fc(out)
        hn = torch.stack(hidden_states, dim=0)
        cn = torch.stack(cell_states, dim=0)
        return out, hn, cn
