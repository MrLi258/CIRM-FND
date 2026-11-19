"""R0 · cirm_dual_noalign_v1."""
from cirm_attempts.issue6_methods import AlignmentHead


class Model(AlignmentHead):
    def __init__(self, num_domains=8, h=768, **kwargs):
        super().__init__("R0", num_domains=num_domains, h=h, **kwargs)
