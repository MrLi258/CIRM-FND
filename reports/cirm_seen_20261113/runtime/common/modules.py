"""共享张量构件与完整文本模型封装。

约定：h[B,L,h]、a[B,L]（右 padding）、logits[B]。模型目录的 Model 是
下游 head；TextModel 负责 tokenizer/真实编码器及冻结模式管理。
"""

import torch
from torch import nn
from dataclasses import dataclass
import torch.nn.functional as F


@dataclass
class ModelOutput:
    """统一输出：未过 Sigmoid 的 logits 和训练/诊断所需中间张量。"""

    logits: torch.Tensor
    aux: dict


def mean_pool(h, a):
    """CIRM 式 (5)：sum(a*H)/max(sum(a),1)，忽略 padding。"""
    return (h * a.unsqueeze(-1)).sum(1) / a.sum(1, keepdim=True).clamp_min(1)


class GradientReverse(torch.autograd.Function):
    """CIRM 式 (6) / EANN：前向恒等，反向乘 -1；系数由外部损失承担。"""

    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -g


def grl(x):
    return GradientReverse.apply(x)


def mlp(a, b, c):
    return nn.Sequential(nn.Linear(a, b), nn.ReLU(), nn.Linear(b, c))


class TextCNN(nn.Module):
    """CIRM 式 (9)–(10)：多窗口卷积→可选 ReLU→有效窗口 max→拼接。

    默认窗口 1/2/3/5/10，每窗口 64 通道，输出 [B,320]。
    MDFEND/M3FEND 保留作者 linear-convolution 约定，调用 relu=False。
    """

    def __init__(self, h, channels=64, kernels=(1, 2, 3, 5, 10), relu=True):
        super().__init__()
        self.kernels = kernels
        self.relu = relu
        self.convs = nn.ModuleList(nn.Conv1d(h, channels, k) for k in kernels)
        self.output_dim = channels * len(kernels)

    def forward(self, h, a):
        assert (a[:, 1:] <= a[:, :-1]).all(), "right-padding required"
        length = a.sum(1)
        x = (h * a.unsqueeze(-1)).transpose(1, 2)
        if x.shape[-1] < max(self.kernels):
            x = F.pad(x, (0, max(self.kernels) - x.shape[-1]))
        out = []
        for k, conv in zip(self.kernels, self.convs):
            v = conv(x)
            v = F.relu(v) if self.relu else v
            valid = (
                torch.arange(v.shape[-1], device=h.device)[None, :]
                < (length - k + 1).clamp_min(1)[:, None]
            )
            # 短于卷积核时允许一个补零窗口；其他 padding 窗口不参与 max。
            out.append(v.masked_fill(~valid[:, None, :], float("-inf")).amax(-1))
        return torch.cat(out, 1)


class HeadBase(nn.Module):
    """下游网络接口。Token IDs 必须先经 TextModel；H 缓存走 forward_from_hidden。"""

    def forward(self, input_ids, attention_mask, return_aux=False):
        # Encoder is attached by the public text model; heads expose cached-H entry.
        raise RuntimeError(
            "Use TextModel for token IDs; forward_from_hidden for cached H"
        )


class TextModel(nn.Module):
    """纯正文的完整模型：真实 tokenizer/encoder → 下游 head。

    trainable=True 仅表示可建立编码器梯度，不代表公共训练器支持 finetune；
    本项目验收与命令入口仍限定 frozen FP32 轨道。
    """

    def __init__(self, head, encoder_path, trainable=False, max_length=128):
        super().__init__()
        from transformers import AutoModel, AutoTokenizer

        self.encoder = AutoModel.from_pretrained(
            encoder_path, local_files_only=True, attn_implementation="eager"
        )
        self.tokenizer = AutoTokenizer.from_pretrained(
            encoder_path, local_files_only=True
        )
        self.tokenizer.padding_side = "right"
        self.head = head
        self.trainable = trainable
        self.max_length = max_length
        self.encoder.requires_grad_(trainable)
        self.encoder.eval()

    def train(self, mode=True):
        """冻结编码器即使在整个模型 train() 后也保持 eval，关闭其 dropout。"""
        super().train(mode)
        if not self.trainable:
            self.encoder.eval()
        return self

    def forward(self, input_ids, attention_mask, return_aux=False):
        """CIRM 式 (2)：H=Fθ(x,a)；冻结时只有 head 的参数保留训练梯度。"""
        with torch.set_grad_enabled(self.trainable and self.training):
            h = self.encoder(
                input_ids=input_ids, attention_mask=attention_mask
            ).last_hidden_state
        return self.head.forward_from_hidden(
            h * attention_mask.unsqueeze(-1), attention_mask, return_aux=return_aux
        )

    @torch.no_grad()
    def predict_texts(self, texts):
        """只接收正文列表，返回 P(fake)；max_length 从实验配置传入。"""
        self.eval()
        t = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        d = next(self.parameters()).device
        return (
            self(t["input_ids"].to(d), t["attention_mask"].to(d))
            .logits.sigmoid()
            .cpu()
            .tolist()
        )


def distribution(logits):
    """CIRM 式 (12)/(19)：[1-sigmoid(logit), sigmoid(logit)]。"""
    p = logits.float().sigmoid()
    return torch.stack((1 - p, p), -1)


def js(p, q):
    """CIRM 式 (20)：0.5 KL(p||m)+0.5 KL(q||m)，按样本返回，FP32 稳定计算。"""
    p = p.float().clamp_min(1e-8)
    q = q.float().clamp_min(1e-8)
    p = p / p.sum(-1, keepdim=True)
    q = q / q.sum(-1, keepdim=True)
    b = (p + q) / 2
    return 0.5 * ((p * (p.log() - b.log())).sum(-1) + (q * (q.log() - b.log())).sum(-1))


def entropy(p):
    """CIRM 式 (22)：H(p)=-sum p log p，使用自然对数。"""
    return -(p.float() * p.float().clamp_min(1e-8).log()).sum(-1)
