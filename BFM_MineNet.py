import torch
import torch.nn as nn

from bfm_backbone import LightweightFeatureEncoder
from bfm_modules import (
    BoundaryConstrainedDecoder,
    BoundaryGuidedFrequencyModulation,
    LightweightStripContextAggregation,
    SelectiveStateSpaceLite,
    VegetationBoundaryPrior,
)


class BFMMineNet(nn.Module):
    def __init__(
        self,
        num_classes=2,
        encoder_widths=(32, 64, 128, 192),
        encoder_depths=(2, 2, 4, 2),
        bfm_stages=(2, 3, 4),
        frequency_mode="filter",
        use_selective_context=True,
        context_module="strip",
        use_noise_aware_downsample=True,
        use_boundary_attention=True,
    ):
        super().__init__()
        if context_module not in ("strip", "selective"):
            raise ValueError("context_module must be 'strip' or 'selective'.")
        self.encoder = LightweightFeatureEncoder(
            in_channels=5,
            widths=encoder_widths,
            depths=encoder_depths,
            use_noise_aware_downsample=use_noise_aware_downsample,
        )
        self.vegetation_prior = VegetationBoundaryPrior()
        self.bfm2 = BoundaryGuidedFrequencyModulation(
            encoder_widths[1], use_frequency=2 in bfm_stages, frequency_mode=frequency_mode
        )
        self.bfm3 = BoundaryGuidedFrequencyModulation(
            encoder_widths[2], use_frequency=3 in bfm_stages, frequency_mode=frequency_mode
        )
        self.bfm4 = BoundaryGuidedFrequencyModulation(
            encoder_widths[3], use_frequency=4 in bfm_stages, frequency_mode=frequency_mode
        )
        if not use_selective_context:
            self.context4 = nn.Identity()
        elif context_module == "strip":
            self.context4 = LightweightStripContextAggregation(encoder_widths[3])
        else:
            self.context4 = SelectiveStateSpaceLite(encoder_widths[3])
        self.decoder = BoundaryConstrainedDecoder(
            encoder_channels=encoder_widths,
            num_classes=num_classes,
            use_boundary_attention=use_boundary_attention,
        )

    def forward(self, x, return_aux=False):
        if x.dim() != 4:
            raise ValueError("Input must be a BCHW tensor.")
        if x.shape[1] != 5:
            raise ValueError("BFM-MineNet expects five bands: R, G, B, NIR, NDVI.")

        ndvi = x[:, 4:5]
        prior = self.vegetation_prior(ndvi)

        f1, f2, f3, f4 = self.encoder(x)
        f2, edge2 = self.bfm2(f2, prior)
        f3, edge3 = self.bfm3(f3, prior)
        f4, edge4 = self.bfm4(f4, prior)
        f4 = self.context4(f4)

        seg_logits, boundary_logits, aux_seg_logits, boundary_attention = self.decoder(
            (f1, f2, f3, f4),
            (edge2, edge3, edge4),
            output_size=x.shape[-2:],
            vegetation_prior=prior,
        )
        if return_aux:
            return {
                "logits": seg_logits,
                "seg_logits": seg_logits,
                "aux_seg_logits": aux_seg_logits,
                "boundary_logits": boundary_logits,
                "edge_logits": (edge2, edge3, edge4),
                "vegetation_prior": prior,
                "boundary_attention": boundary_attention,
            }
        return seg_logits
