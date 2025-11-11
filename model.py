import torch.nn as nn
import torch.nn.functional as F
import pytorch_lightning as pl

class BiLstmBoundaryModelWithFeatures(pl.LightningModule):
    def __init__(
        self,
        vocab_size,
        emb_dim_phone=96,
        emb_dim_feat=16,
        hidden_dim=256,
        max_word_len_bucket=20,
        lr=1e-3,
    ):
        super().__init__()
        self.save_hyperparameters()

        self.emb_phone = nn.Embedding(vocab_size, emb_dim_phone, padding_idx=0)

        # тип слова: 0..3
        self.emb_wtype = nn.Embedding(4, emb_dim_feat, padding_idx=0)
        # длина слова: 0..max_word_len_bucket
        self.emb_wlen  = nn.Embedding(max_word_len_bucket + 1, emb_dim_feat, padding_idx=0)
        # позиция в слове: 0..3
        self.emb_pos   = nn.Embedding(4, emb_dim_feat, padding_idx=0)

        input_dim = emb_dim_phone + 3 * emb_dim_feat

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
            dropout=0.3,
        )
        self.dropout = nn.Dropout(0.3)
        self.fc = nn.Linear(hidden_dim * 2, 1)
        self.lr = lr

    def forward(self, x, types, lens, poss, lengths):
        # x, types, lens, poss: [B, T]
        emb_p = self.emb_phone(x)
        emb_t = self.emb_wtype(types)
        emb_l = self.emb_wlen(lens)
        emb_s = self.emb_pos(poss)

        emb = torch.cat([emb_p, emb_t, emb_l, emb_s], dim=-1)  # [B, T, D]

        packed = nn.utils.rnn.pack_padded_sequence(
            emb, lengths.cpu(), batch_first=True, enforce_sorted=False
        )
        out_packed, _ = self.lstm(packed)
        out, _ = nn.utils.rnn.pad_packed_sequence(out_packed, batch_first=True)
        out = self.dropout(out)
        logits = self.fc(out).squeeze(-1)
        return logits

    def _step(self, batch, stage="train"):
        x, types, lens, poss, y, lengths = batch
        logits = self(x, types, lens, poss, lengths)

        pad_mask = (x != 0).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, y, weight=pad_mask, reduction="sum"
        ) / pad_mask.sum().clamp_min(1.0)

        self.log(f"{stage}_loss", loss, prog_bar=True)
        return loss

    def training_step(self, batch, batch_idx):
        return self._step(batch, "train")

    def validation_step(self, batch, batch_idx):
        self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)
