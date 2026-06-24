import torch
import torch.nn as nn


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.3,
        bidirectional=True,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        lstm_out_dim = hidden_size * self.num_directions

        self.head = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths):
        lengths_cpu = lengths.detach().cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )

        packed_out, (h_n, c_n) = self.lstm(packed)

        if self.bidirectional:
            forward_last = h_n[-2]
            backward_last = h_n[-1]
            last_out = torch.cat([forward_last, backward_last], dim=1)
        else:
            last_out = h_n[-1]

        return self.head(last_out)


class BiGRUClassifier(nn.Module):
    def __init__(
        self,
        input_dim,
        hidden_size,
        num_layers,
        num_classes,
        dropout=0.3,
        bidirectional=True,
    ):
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1

        self.gru = nn.GRU(
            input_size=input_dim,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=bidirectional,
        )

        gru_out_dim = hidden_size * self.num_directions

        self.head = nn.Sequential(
            nn.Linear(gru_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x, lengths):
        lengths_cpu = lengths.detach().cpu()

        packed = nn.utils.rnn.pack_padded_sequence(
            x,
            lengths_cpu,
            batch_first=True,
            enforce_sorted=False,
        )

        packed_out, h_n = self.gru(packed)

        if self.bidirectional:
            forward_last = h_n[-2]
            backward_last = h_n[-1]
            last_out = torch.cat([forward_last, backward_last], dim=1)
        else:
            last_out = h_n[-1]

        return self.head(last_out)
