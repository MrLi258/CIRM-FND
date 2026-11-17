"""C: complementary mask with class-conditional source adversary."""
from cirm_attempts.components import CIRMHead


class Model(CIRMHead):
    def __init__(self, num_domains=8, h=768, **kwargs):
        super().__init__("cirm_mask_cond_v1", num_domains=num_domains, h=h, **kwargs)
