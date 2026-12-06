"""Corrected Hybrid model extracted from train_new_note.ipynb (cell 3)."""
import segmentation_models_pytorch as smp
from .attention import DualAttention
from .transformer import TransformerBlock


class CorrectedHybrid(smp.UnetPlusPlus):
    def __init__(self):
        super().__init__(
            encoder_name="efficientnet-b4",
            encoder_weights=None,
            in_channels=3,
            classes=1
        )
        self.hybrid_attention = DualAttention(448)
        self.hybrid_transformer = TransformerBlock(dim=448, num_heads=4)

    def forward(self, x):
        self.check_input_shape(x)
        features = self.encoder(x)
        features[-1] = self.hybrid_attention(features[-1])
        features[-1] = self.hybrid_transformer(features[-1])
        decoder_output = self.decoder(features)
        masks = self.segmentation_head(decoder_output)
        if self.classification_head is not None:
            labels = self.classification_head(features[-1])
            return masks, labels
        return masks
