import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

class AttentionMIL(nn.Module):
    def __init__(
        self,
        encoder,
        embedding_dim,
        hidden_dim=128,
        num_classes=2,
        window_batch_size=1,
        freeze_encoder_stages=0,
        dropout=0.0,
    ):
        super().__init__()
        if window_batch_size <= 0:
            raise ValueError("window_batch_size must be positive")

        self.encoder = encoder
        self.window_batch_size = window_batch_size
        if isinstance(freeze_encoder_stages, bool) or not isinstance(
            freeze_encoder_stages, int
        ):
            raise ValueError("freeze_encoder_stages must be an integer")
        if freeze_encoder_stages < 0:
            raise ValueError("freeze_encoder_stages cannot be negative")

        if hasattr(encoder, "stem") and all(
            hasattr(encoder, f"layer{index}") for index in range(1, 5)
        ):
            encoder_stages = [
                encoder.stem,
                *(getattr(encoder, f"layer{index}") for index in range(1, 5)),
            ]
        elif hasattr(encoder, "patch_embed") and hasattr(encoder, "features"):
            transformer_stages = [
                module
                for module in encoder.features
                if isinstance(module, nn.Sequential)
            ]
            encoder_stages = [encoder.patch_embed, *transformer_stages]
        elif freeze_encoder_stages:
            raise ValueError(
                "Freezing encoder stages is not supported for this encoder"
            )
        else:
            encoder_stages = []

        if freeze_encoder_stages > len(encoder_stages):
            raise ValueError(
                f"freeze_encoder_stages must be between 0 and "
                f"{len(encoder_stages)} for this encoder"
            )

        self.frozen_encoder_stages = tuple(
            encoder_stages[:freeze_encoder_stages]
        )
        for stage in self.frozen_encoder_stages:
            for parameter in stage.parameters():
                parameter.requires_grad = False
        self.encoder_frozen = not any(
            parameter.requires_grad for parameter in self.encoder.parameters()
        )

        self.attention_v = nn.Linear(embedding_dim, hidden_dim)
        self.attention_u = nn.Linear(embedding_dim, hidden_dim)
        self.attention_w = nn.Linear(hidden_dim, 1, bias=False)
        self.dropout = nn.Dropout(p=dropout)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def train(self, mode=True):
        super().train(mode)
        if not mode:
            self.encoder.eval()
        else:
            for module in self.encoder.modules():
                if isinstance(module, nn.BatchNorm3d):
                    module.eval()
            for stage in self.frozen_encoder_stages:
                stage.eval()
        return self

    def forward(self, bags):
        task_logits = []
        encoder_device = next(self.encoder.parameters()).device

        for windows in bags:
            embeddings = []
            for window_batch in windows.split(self.window_batch_size):
                window_batch = window_batch.to(encoder_device, non_blocking=True)
                if self.encoder_frozen:
                    with torch.no_grad():
                        embeddings.append(self.encoder(window_batch))
                elif self.training:
                    embeddings.append(
                        checkpoint(self.encoder, window_batch, use_reentrant=False)
                    )
                else:
                    embeddings.append(self.encoder(window_batch))

            h = torch.cat(embeddings, dim=0)
            scores = self.attention_w(
                torch.tanh(self.attention_v(h))
                * torch.sigmoid(self.attention_u(h))
            ).squeeze(-1)
            weights = torch.softmax(scores, dim=0)
            task_embedding = (weights[:, None] * h).sum(dim=0)
            task_logits.append(self.classifier(self.dropout(task_embedding)))

        return torch.stack(task_logits)  # [batch_size, 2]