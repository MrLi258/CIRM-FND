"""Code-grounded module/shape atlas. CPU only; never edits training/config files.

SVGs are editable vector diagrams, accompanied by runtime hook traces, a PDF
atlas and offline HTML index. Shape probes are synthetic engineering checks,
not additional training, real-data smoke tests or reported model scores.
"""
from __future__ import annotations
import collections
import datetime
import hashlib
import heapq
import html
import inspect
import json
import math
import os
from pathlib import Path
import textwrap
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pymupdf as fitz
import torch
from torch import nn
import yaml
from common.io import ROOT, read_json, write_json, sha
from common.registry import DIRECTORIES, build, load_component
from common.training import code_hash

OUT = ROOT / "docs/architecture"
PDF = ROOT / "output/pdf/model_architecture_atlas.pdf"
COLORS = {"input": ("#eaf1fc", "#265ca4"), "model": ("#e7f4ef", "#167b64"),
          "train": ("#fff2dc", "#a76810"), "reference": ("#f1ebfa", "#7354a4"),
          "state": ("#edf0f4", "#536277")}
MONO = fitz.Font("cour")
SANS = fitz.Font("helv")
DIAGRAMS = []


def source_ref(path, symbol=None):
    p = ROOT / path
    lines = p.read_text(encoding="utf-8").splitlines()
    if symbol:
        token = symbol.split(".")[-1]
        line = next((i+1 for i, v in enumerate(lines) if f"def {token}(" in v or f"class {token}(" in v), 1)
    else:
        line = 1
    return f"{path}:{line}"


class Diagram:
    def __init__(self, key, model, title, subtitle, note):
        self.key, self.model, self.title = key, model, title
        self.subtitle, self.note = subtitle, note
        self.nodes, self.edges = [], []
        DIAGRAMS.append(self)

    def n(self, key, col, row, title, inp, out, detail="", src="", kind="model"):
        self.nodes.append(dict(id=key, col=col, row=row, title=title, input=inp, output=out,
                               detail=detail, source=src, kind=kind))
        return key

    def e(self, a, b, label="", train=False):
        self.edges.append(dict(source=a, target=b, label=label, train=train))


def shared_input(d, col=1, row=0, key="H", reference=False):
    return d.n(key, col, row, "Frozen text encoder / shared", "texts[B] -> ids,a [B,L]", "H [B,L,768]; a [B,L]",
               "DG L=128; reference L=170\nFP32 compute; FP16 cache -> FP32",
               source_ref("common/data.py", "get_features"), "input")


def output(d, col, row, parent, dims="[B,1]", key="out"):
    d.n(key, col, row, "Binary output / inference", f"classifier logits {dims}", "logits [B]; p_fake [B]",
        "squeeze / sigmoid; threshold 0.5\ny=0 real; y=1 fake", source_ref("common/modules.py", "ModelOutput"), "input")
    d.e(parent, key, "logits")


def define_diagrams():
    d = Diagram("shared_encoder", "shared", "SHARED 01 / Text encoding contract", "One real pretrained encoder; deterministic token cache in the frozen profile",
                "L is the padded batch length (DG configured maximum 128; reference 170). All diagrams use h=768.")
    d.n("text",0,0,"News text / tokenizer","B text strings","ids,a [B,L] (int64)","Right padding; a is 1 on valid tokens",source_ref("common/data.py","get_features"),"input")
    d.n("emb",1,0,"Token + position + type embeddings","ids [B,L]","X [B,L,768]","Chinese BERT vocab 21128\nEnglish RoBERTa vocab 50265","pretrained/{zh,en}/config.json","input")
    d.n("qkv",1,1,"Self-attention / 12 heads","X [B,L,768]; key mask a","attention result [B,L,768]","Q,K,V [B,12,L,64]\nscores/probabilities [B,12,L,L]","12 encoder layers; pretrained config","input")
    d.n("ffn",1,2,"Residual + LayerNorm + FFN","[B,L,768]","[B,L,768]","FFN 768 -> 3072 -> 768\n12 transformer layers; eval/frozen","AutoModel.from_pretrained(...)","input")
    d.n("mask",1,3,"Final hidden layer + padding mask","last_hidden_state [B,L,768]","H = a * hidden [B,L,768]","a expanded to [B,L,1]\nHF pooler output is not consumed",source_ref("common/data.py","get_features"),"input")
    d.n("cache",0,4,"Content-addressed token cache","H FP32; a int64","per sample H [L,768] FP16","Shared across folds/models/seeds\nOnly permitted split IDs are read",source_ref("common/data.py","get_features"),"state")
    d.n("head",2,4,"Downstream model / common contract","H [B,L,768] FP32; a [B,L]","ModelOutput(logits [B], aux)","Training uses cached H\nTextModel provides online inference",source_ref("common/modules.py","TextModel"))
    for a,b in [("text","emb"),("emb","qkv"),("qkv","ffn"),("ffn","mask"),("mask","cache"),("mask","head"),("cache","head")]:d.e(a,b)
    d = Diagram("shared_textcnn", "shared", "SHARED 02 / TextCNN expert internals", "Each expert has five independent Conv1d branches; MoE experts do not share weights",
                "L'=max(L,10). For each sample, only max(ell-k+1,1) windows enter max pooling; ell=sum(a).")
    d.n("in",1,0,"Masked token input","H [B,L,768]; a [B,L]","X [B,768,L']","Zero padding; transpose dimensions\nRight-pad to at least 10 tokens",source_ref("common/modules.py","TextCNN"),"input")
    d.n("conv",1,1,"Five Conv1d branches","X [B,768,L']","v_k [B,64,L'-k+1]","k = 1,2,3,5,10; stride=1\nweight per branch [64,768,k]",source_ref("common/modules.py","TextCNN"))
    d.n("act",1,2,"Activation policy","v_k [B,64,L'-k+1]","same shape","ReLU: TextCNN/PlainMoE/CIRM/EANN\nNo ReLU: MDFEND/M3FEND",source_ref("common/modules.py","TextCNN"))
    d.n("pool",1,3,"Valid-window max pooling","v_k + valid windows [B,L'-k+1]","five vectors [B,64]","Invalid windows masked to -inf\nShort text: one padded window kept",source_ref("common/modules.py","TextCNN"))
    d.n("cat",1,4,"Concatenate five scales","5 x [B,64]","e_k [B,320]","Example L=128: conv lengths\n128,127,126,124,119",source_ref("common/modules.py","TextCNN"))
    for a,b in zip(["in","conv","act","pool"],["conv","act","pool","cat"]):d.e(a,b)

    for mid in ("erm","textcnn","bigru","vrex","groupdro"):
        folder=DIRECTORIES[mid]; src=source_ref(f"{folder}/model.py","Model")
        train=mid in ("vrex","groupdro")
        d=Diagram(mid,mid,f"{folder} / Network and objective","Pure article-text DG | h=768, L=128, Ds=8 (Weibo21) or 2 (En-3)",
                  "VREx/GroupDRO also support backbone=plain_moe; replace the ERM feature path with the PlainMoE graph, keeping this risk objective." if train else "Labels are only consumed by the training loss; inference uses text alone.")
        shared_input(d)
        if mid=="textcnn":
            d.n("z",1,1,"TextCNN features","H [B,L,768]; a [B,L]","z [B,320]","5 kernels x 64 channels; ReLU\nSee SHARED 02 for every conv shape",src)
            width=320
        elif mid=="bigru":
            d.n("pack",1,1,"Pack valid sequences + bidirectional GRU","H [B,L,768]; lengths [B]","packed.data [sum(ell),512]","GRU input=768; hidden=256 per dir\n1 layer; h_n [2,B,256]",src)
            d.n("z",1,2,"Unpack + masked mean","sequence [B,L,512]; a [B,L]","z [B,512]","total_length=L; ignore padded tokens",src)
            d.e("pack","z","sequence");width=512
        else:
            d.n("z",1,1,"Valid-token mean pooling","H [B,L,768]; a [B,L]","z [B,768]","sum(a*H) / clamp(sum(a), min=1)",source_ref("common/modules.py","mean_pool"));width=768
        d.e("H","pack" if mid=="bigru" else "z","H,a")
        r=3 if mid=="bigru" else 2
        d.n("cls",1,r,f"Linear classifier / {width} -> 1",f"z [B,{width}]","s [B,1]",f"weight [1,{width}]; bias [1]",src)
        d.e("z","cls","z");output(d,1,r+1,"cls")
        d.n("labels",2,r,"Source supervision","y [B] int64; domain d [B]","per-sample BCE [B]","No target labels during training",source_ref("common/training.py","train_step"),"train")
        d.e("cls","labels","logits",True)
        if train:
            d.n("risks",2,r+1,"Per-domain empirical risks","BCE [B]; d [B]","R [Ds]","R_d = mean BCE of source domain d\nAll source domains in logical batch",source_ref(f"{folder}/loss.py","objective"),"train")
            d.e("labels","risks","BCE,d",True)
            if mid=="vrex":
                d.n("loss",2,r+2,"VREx objective","R [Ds]","scalar loss []","mean(R) + scale * var(R)\nunbiased=False; no extra network",source_ref("VREx/loss.py","objective"),"train")
            else:
                d.n("loss",2,r+2,"GroupDRO state + objective","R [Ds]; log_q buffer [Ds]","scalar loss []; updated log_q [Ds]","log_q += .01 * stopgrad(R)\nnormalize; L=sum(stopgrad(q)*R)",source_ref("GroupDRO/loss.py","objective"),"train")
            d.e("risks","loss","R",True)
        else:
            d.n("loss",2,r+1,"Binary classification loss","BCE [B]","scalar mean BCE []","BCEWithLogits; no auxiliary terms",source_ref("common/losses.py","classification_objective"),"train")
            d.e("labels","loss","BCE",True)

    d=Diagram("plain_moe","plain_moe","PlainMoE / Domain-blind mixture of experts","Pure article-text DG | five dense experts | feature mixture", "Default grl_z=False. Optional grl_z adds a 320->128->Ds GRL head in the shared loss; no CIRM mask or counterfactual path.")
    shared_input(d)
    d.n("pool",0,1,"Valid-token mean","H [B,L,768]; a [B,L]","c [B,768]","No domain embedding",source_ref("PlainMoE/model.py","forward_from_hidden"))
    d.n("cnn",2,1,"Five independent TextCNN experts","H [B,L,768]; a [B,L]","E [B,5,320]","Each CNN: 5 kernels x 64; ReLU\nAll experts execute; no top-k",source_ref("PlainMoE/model.py","Model"))
    d.n("gate",0,2,"Router MLP + softmax","c [B,768]","g [B,5]","Linear 768->128; ReLU\nLinear 128->5; softmax over experts",source_ref("PlainMoE/model.py","Model"))
    d.n("mix",1,3,"Feature mixture","g[:,:,None] [B,5,1]; E [B,5,320]","z [B,320]","z = sum_k g_k * E_k",source_ref("PlainMoE/model.py","forward_from_hidden"))
    d.n("cls",1,4,"Linear classifier + BCE","z [B,320]; training y [B]","logits [B]; p_fake [B]","Linear 320->1; squeeze; sigmoid\nTraining: mean BCEWithLogits []",source_ref("PlainMoE/model.py","Model"))
    for a,b,l in [("H","pool","H,a"),("H","cnn","H,a"),("pool","gate","c"),("gate","mix","g"),("cnn","mix","E"),("mix","cls","z")]:d.e(a,b,l)

    d=Diagram("eann_text","eann_text","EANN-Text / Shared CNN and adversarial domain head","Source-only text adaptation | target data excluded", "GRL is identity in the forward pass and negates the feature gradient. Domain-classifier gradients are not reversed.")
    shared_input(d)
    d.n("cnn",1,1,"TextCNN feature extractor","H [B,L,768]; a [B,L]","z [B,320]","5 kernels x 64 channels; ReLU",source_ref("EANN-Text/model.py","Model"))
    d.n("cls",0,2,"Authenticity MLP","z [B,320]","logits [B]","320->384; ReLU; 384->1; squeeze",source_ref("EANN-Text/model.py","Model"))
    d.n("grl",2,2,"GRL + domain MLP","z [B,320]","domain logits [B,Ds]","GRL(z); 320->384; ReLU; 384->Ds",source_ref("common/losses.py","classification_objective"),"train")
    d.n("bce",0,3,"Authenticity loss / inference","logits [B]; training y [B]","BCE []; inference p_fake [B]","sigmoid only for probability output",source_ref("common/losses.py","classification_objective"))
    d.n("ce",2,3,"Domain cross-entropy","domain logits [B,Ds]; d [B]","CE_domain []","d=source domain only",source_ref("common/losses.py","classification_objective"),"train")
    d.n("loss",1,4,"Total objective","BCE []; CE_domain []; scale []","L []","BCE + 0.1 * scale * CE_domain",source_ref("common/losses.py","classification_objective"),"train")
    for a,b in [("H","cnn"),("cnn","cls"),("cnn","grl"),("cls","bce"),("grl","ce"),("bce","loss"),("ce","loss")]:d.e(a,b,train=b in ("grl","ce","loss"))

    d=Diagram("cirm_fnd","cirm_fnd","CIRM-FND / Clean forward and pure-text inference","Proposed implementation v1 | Method equations (2)-(12) | one shared downstream network", "c and u are training auxiliary outputs. Domain heads, donors and consistency losses are expanded on the next CIRM sheet. Default unmasked_* flags are false.")
    shared_input(d)
    d.n("mask",1,1,"Token mask / mask_net","H [B,L,768]","M [B,L,1]","768->128; tanh; 128->1; sigmoid\nM = a * mask; no LayerNorm",source_ref("CIRM-FND/model.py","Model"))
    d.n("hc",0,2,"Candidate invariant token branch","M [B,L,1]; H [B,L,768]","Hc = M*H [B,L,768]","Experts consume Hc by default",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("hs",2,2,"Domain-related token branch","M [B,L,1]; H [B,L,768]","Hs = (1-M)*H [B,L,768]","c=Pool(Hc,a); u=Pool(Hs,a)\nc,u each [B,768]",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("u",2,3,"Domain-related valid-token mean","Hs [B,L,768]; a [B,L]","u [B,768]","Used by specific-domain head and donor\nSee the CIRM training sheet",source_ref("common/modules.py","mean_pool"))
    d.n("gate",0,3,"Pool + content router","Hc [B,L,768]; a [B,L]","c [B,768] -> g [B,5]","MLP 768->128(ReLU)->5; softmax\nunmasked_router_input: use Pool(H)",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("experts",1,3,"Five independent TextCNN experts","Hc [B,L,768]; a [B,L]","E [B,5,320]","ReLU CNNs; all five evaluated\nunmasked_expert_input: use H",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("mix",1,4,"Dense feature mixture","g [B,5]; E [B,5,320]","z [B,320]","sum over experts of g[:,:,None]*E",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("out",1,5,"Authenticity head","z [B,320]","logits [B]; P [B,2]","Linear 320->1; squeeze; p=sigmoid\nP=[1-p,p]; pure-text inference",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    for a,b,l in [("H","mask","H"),("H","hc","H"),("H","hs","H"),("mask","hc","M"),("mask","hs","M"),("hs","u","Hs,a"),("hc","gate","Hc,a"),("hc","experts","Hc,a"),("gate","mix","g"),("experts","mix","E"),("mix","out","z")]:d.e(a,b,l)

    d=Diagram("cirm_training","cirm_fnd","CIRM-FND / Training branches and counterfactual losses","Method equations (6)-(7), (13)-(23) | same model parameters on clean and perturbed routes", "sg stops gradients through the entire Htilde construction and clean JS references. It does not freeze the shared perturbed network. Losses are scalar [].")
    d.n("clean",0,0,"Clean forward / previous sheet","H [B,L,768]; a [B,L]","M [B,L,1]; Hc,Hs [B,L,768]","c,u [B,768]; g [B,5]; P [B,2]\nlogits [B] -> BCE(logits,y)",source_ref("CIRM-FND/model.py","forward_from_hidden"))
    d.n("labels",2,0,"Source-only supervision","y [B]; domain d [B]","donor index j [B]; valid V [B]","Same label; different source domain\nCurrent source_train batch only",source_ref("CIRM-FND/loss.py","donors"),"train")
    d.n("construct",1,1,"Counterfactual token construction","Hc,Hs,M,u_j; alpha [B,1,1]","Htilde [B,L,768]","sg(Hc+(1-alpha)Hs\n +alpha*(1-M)*u_j[:,None,:])*a",source_ref("CIRM-FND/loss.py","perturb"),"train")
    d.n("domains",2,1,"Two source-domain heads","u [B,768]; GRL(c) [B,768]","specific/invariant logits [B,Ds]","Each: 768->128(ReLU)->Ds\nTwo CE losses; weights .1 and .1",source_ref("CIRM-FND/model.py","Model"),"train")
    d.n("perturbed",1,2,"Same mask/router/experts/head","Htilde [B,L,768]; a [B,L]","gtilde [B,5]; Ptilde [B,2]","Parameter sharing, not a second model\nNo second pretrained-encoder pass",source_ref("CIRM-FND/loss.py","objective"),"train")
    d.n("route",0,3,"Routing consistency","sg(g),gtilde [B,5]; valid [B]","L_route []","mean_valid JS; weight=1\nNo valid donor -> zero",source_ref("CIRM-FND/loss.py","objective"),"train")
    d.n("pred",1,3,"Prediction consistency","sg(P),Ptilde [B,2]; valid [B]","L_prediction []","mean_valid JS; weight=1\nalpha ~ Uniform(0,.2)",source_ref("CIRM-FND/loss.py","objective"),"train")
    d.n("spec",2,3,"Expert specialization","g [B,5]; mean(g) [5]","L_specialization []","mean entropy(g)-entropy(mean(g))\nWeight .01; negative values allowed",source_ref("CIRM-FND/loss.py","objective"),"train")
    d.n("loss",1,4,"Weighted total / backward","BCE + 5 auxiliary scalar losses","L [] -> downstream gradients","L=BCE+scale*(.1Ls+.1La\n +Lroute+Lpred+.01Lspec)",source_ref("CIRM-FND/loss.py","objective"),"train")
    for a,b,l in [("labels","clean","y for BCE"),("clean","construct","Hc,Hs,M,u"),("labels","construct","j,V"),("clean","domains","u,c"),("labels","domains","d"),("construct","perturbed","sg(Htilde)"),("perturbed","route","gtilde"),("perturbed","pred","Ptilde"),("clean","route","sg(g)"),("clean","pred","sg(P)"),("clean","spec","g"),("route","loss","Lroute"),("pred","loss","Lpred"),("spec","loss","Lspec"),("domains","loss","Ls,La"),("clean","loss","BCE")]:d.e(a,b,l,True)

    d=Diagram("mdfend","mdfend","MDFEND / Known-domain reference","author_core_compat_v1 | Weibo21 reference | D=9, L=170", "Known domain is a required inference input. This architecture must not be presented as domain-blind DG. All five CNN experts use linear convolution (no ReLU).")
    shared_input(d,0)
    d.n("domain",2,0,"Known domain ID","domain [B] int64","embedding [B,768]","Embedding table [9,768]",source_ref("MDFEND/model.py","Model"),"reference")
    d.n("pool",0,1,"Learned attention pooling","H [B,L,768]; a [B,L]","pooled [B,768]","Linear 768->1: [B,L,1]\nmasked token softmax [B,L]",source_ref("MDFEND/model.py","forward_from_hidden"))
    d.n("gate",2,1,"Known-domain content router","concat(embed,pooled) [B,1536]","g [B,5]","1536->384(ReLU)->5; softmax",source_ref("MDFEND/model.py","Model"),"reference")
    d.n("experts",0,2,"Five linear-convolution CNN experts","H [B,L,768]; a [B,L]","E [B,5,320]","5 kernels x 64 per expert\nNo Conv ReLU; valid-window max",source_ref("MDFEND/model.py","Model"))
    d.n("mix",1,3,"Feature mixture","E [B,5,320]; g [B,5]","z [B,320]","sum(g[:,:,None] * E, dim=1)",source_ref("MDFEND/model.py","forward_from_hidden"))
    d.n("classifier",1,4,"BN classifier / reference head","z [B,320]","logits [B]; p_fake [B]","320->384; BatchNorm384; ReLU\nDropout .2; 384->1; squeeze",source_ref("MDFEND/model.py","Model"))
    for a,b,l in [("H","pool","H,a"),("H","experts","H,a"),("domain","gate","embedding"),("pool","gate","pooled"),("experts","mix","E"),("gate","mix","g"),("mix","classifier","z")]:d.e(a,b,l)

    d=Diagram("m3fend","m3fend","M3FEND / Multi-view experts and log-domain fusion","author_core_compat_v1 | En-3 auxiliary-input reference | D=3, L=170", "Required at inference: known domain and real 222-dimensional auxiliary features. Memory routing is expanded in M3FEND / Memory. No zero-filled auxiliary substitute.")
    shared_input(d,0)
    d.n("aux",1,0,"Real auxiliary feature vector","content38+comments76+gap76+style32","auxiliary [B,222]","emotion=[content,comments,gap] [B,190]\nstyle [B,32]; sample_id aligned",source_ref("common/reference.py","attach_auxiliary"),"reference")
    d.n("memory",2,0,"Memory routing / next sheet","H,a; auxiliary [B,222]; domain [B]","gates [B,50]","Memory [3,10,990]; known domain\nRouter 1536->384(ReLU)->50",source_ref("M3FEND/model.py","forward_from_hidden"),"reference")
    d.n("semantic",0,1,"Seven semantic experts","H [B,L,768]; a [B,L]","7 x [B,320]","Each: TextCNN relu=False\n5 kernels x64 channels",source_ref("M3FEND/model.py","Model"))
    d.n("features",1,1,"Seven emotion + two style MLPs","emotion [B,190]; style [B,32]","7+2 vectors [B,320]","190/32->256; BN/ReLU/Dropout .2\n256->320; BN/ReLU/Dropout .2",source_ref("M3FEND/model.py","feature_mlp"))
    d.n("stack",1,2,"Stack all sixteen experts","7 semantic + 7 emotion + 2 style","E [B,16,320]","Expert count 16 is not gate count 50",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("lnn",1,3,"Log-domain neural fusion (LNN)","E [B,16,320]; W [1,50,16]","F [B,50,320]","expm1(W @ log1p(abs(E)+1e-7))\nW is trainable, not a fixed tensor",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("mix",1,4,"Memory-guided fusion","F [B,50,320]; gates [B,50]","z [B,320]","sum(gates[:,:,None] * F, dim=1)",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("out",1,5,"Classifier + BCE","z [B,320]","logits [B]; p_fake [B]","320->384; BN/ReLU/Dropout .2\n384->1; squeeze; training BCE []",source_ref("M3FEND/model.py","Model"))
    for a,b,l in [("H","semantic","H,a"),("aux","features","190+32"),("H","memory","H,a"),("aux","memory","auxiliary"),("semantic","stack","7 experts"),("features","stack","9 experts"),("stack","lnn","E"),("lnn","mix","F"),("memory","mix","gates"),("mix","out","z")]:d.e(a,b,l)

    d=Diagram("m3_memory","m3fend","M3FEND / Memory read, initialization and write","D=3 known domains, M=10 prototypes per domain, feature width F=768+222=990", "Memory is a checkpointed buffer. KMeans and writes use only the training split. Read path remains available in eval; memory writes are disabled in eval.")
    d.n("pool",0,0,"Semantic attention pooling","H [B,L,768]; a [B,L]","text [B,768]","Linear 768->1; masked softmax [B,L]\nweighted sum over tokens",source_ref("M3FEND/model.py","memory_features"))
    d.n("f",1,0,"Concatenate + L2 normalization","text [B,768]; auxiliary [B,222]","f [B,990]","F.normalize(..., dim=-1, eps=1e-8)",source_ref("M3FEND/model.py","memory_features"))
    d.n("mem",2,0,"Domain prototype memory","KMeans on train f [N_d,990]","memory [D,10,990]","10 centers/domain; seed2021,n_init10\nRegistered buffer; serialized",source_ref("M3FEND/model.py","initialize_memory"),"state")
    d.n("topic",1,1,"Within-domain prototype attention","topic_fc(f) [B,990]; memory","topic weights [B,D,10]","bias-free Linear 990->990\nsoftmax(32*einsum bf,dmf->bdm)",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("sep",1,2,"Read domain-specific prototypes","topic [B,D,10]; memory [D,10,990]","sep [B,D,990]","einsum bdm,dmf->bdf",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("att",1,3,"Across-domain attention","sep [B,D,990]; domain_fc(f) [B,990]","att [B,D]","bias-free 990->990\nsoftmax(32*einsum bdf,bf->bd)",source_ref("M3FEND/model.py","forward_from_hidden"))
    d.n("emb",2,3,"Known and general domain embeddings","domain [B]; embedding table [D,768]","known [B,768]; general [B,768]","general = att @ embedding.weight\nconcat known+general -> [B,1536]",source_ref("M3FEND/model.py","forward_from_hidden"),"reference")
    d.n("gate",2,4,"Fifty-way fusion gate","concat [B,1536]","gates [B,50]","MLP 1536->384(ReLU)->50; softmax",source_ref("M3FEND/model.py","Model"),"reference")
    d.n("write",0,3,"Post-optimizer memory update","sg(f_d) [B_d,990]; domain labels","memory[d] [10,990] updated","A=softmax(32*topic_fc(f_d)*M_d.T)\nM_d*(1-.05*mean A)+.05*A.T*f_d/B_d",source_ref("M3FEND/model.py","update_memory"),"train")
    for a,b,l in [("pool","f","text"),("f","topic","f"),("mem","topic","memory"),("topic","sep","topic"),("mem","sep","memory"),("sep","att","sep"),("f","att","f"),("att","emb","att"),("emb","gate","concat"),("f","write","sg(f)"),("write","mem","update")]:d.e(a,b,l,b=="write" or a=="write")

    d=Diagram("dear","dear","DEAR / Dual representations and authenticity inference","DEAR-paper-reimplementation | frozen encoder-controlled variant | defaults to AdaIN", "The local pooler is a trainable 768->128 layer on the frozen CLS vector, not the pretrained model's pooler. Event ID at training is the source domain ID in this adaptation.")
    shared_input(d)
    d.n("global",0,1,"CLS global perspective","H[:,0] [B,768]","v_global [B,128]","pooler 768->128; tanh\nglobal_projection 128->128",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("local",2,1,"Token-local projection","H [B,L,768]; a [B,L]","local [B,L,128]","Linear 768->128; zero padding",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("views",1,2,"Three-perspective attention / next sheet","v_global [B,128]; local [B,L,128]","representation r [B,128]","Global, global-local, local-local\nV [B,3,128]; weights [B,3]",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("c",0,3,"Content generator","r [B,128]","c [B,128]","Linear 128->128; ReLU",source_ref("DEAR/model.py","Model"))
    d.n("e",2,3,"Event generator","r [B,128]","e [B,128]","Linear 128->128; ReLU\nTraining branch; not needed for p",source_ref("DEAR/model.py","Model"),"train")
    d.n("auth",0,4,"Content discriminator","c [B,128]","two logits [B,2]","128->64; ReLU; Dropout .2; 64->2\nBinary logit = logit1-logit0",source_ref("DEAR/model.py","Model"))
    d.n("evt",2,4,"Event discriminator / training","e [B,128]","domain logits [B,Ds]","128->64; ReLU; Dropout .2; 64->Ds",source_ref("DEAR/model.py","Model"),"train")
    output(d,0,5,"auth",dims="[B,2] (difference)")
    for a,b in [("H","global"),("H","local"),("global","views"),("local","views"),("views","c"),("views","e"),("c","auth"),("e","evt")]:d.e(a,b,train=b in ("e","evt"))

    d=Diagram("dear_attention","dear","DEAR / Exact multi-granularity tensor operations","Code-specific length normalization and aggregation; h'=128", "This implementation sums valid query contributions. It is not standard average-pooled attention: GL is multiplied by ell; LL is summed over valid queries.")
    d.n("global",0,0,"Global query","v_global [B,128]","Q [B,1,128]","From CLS pooler and projection",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("local",2,0,"Projected local tokens","H [B,L,768]","T [B,L,128]","local(H) * a[:,:,None]",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("gl",0,1,"Global-to-local attention","Q [B,1,128]; T.T [B,128,L]","A_gl [B,1,L]","softmax(Q*T.T/sqrt(128))\nMask invalid key tokens",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("ll",2,1,"Local-to-local attention","T [B,L,128]; T.T [B,128,L]","A_ll [B,L,L]","softmax(T*T.T/sqrt(128))\nMask invalid key tokens",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("glv",0,2,"Global-local summary","A_gl*T [B,1,128]","v_gl [B,128]","squeeze(1) * ell [B,1]",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("llv",2,2,"Local-local summary","A_ll*T [B,L,128]","v_ll [B,128]","Mask invalid queries; sum over L",source_ref("DEAR/model.py","forward_from_hidden"))
    d.n("stack",1,3,"Perspective weights","V=stack(global,gl,ll) [B,3,128]","w [B,3]; r [B,128]","w=softmax(mean(V,dim=-1))\nr=sum(w[:,:,None]*V,dim=1)",source_ref("DEAR/model.py","forward_from_hidden"))
    for a,b in [("global","gl"),("local","gl"),("local","ll"),("gl","glv"),("ll","llv"),("global","stack"),("glv","stack"),("llv","stack")]:d.e(a,b)

    d=Diagram("dear_training","dear","DEAR / Two complete training stages","Default AdaIN cross-perturbation followed by generator-only refinement", "Training stages use only source_train. Per-stage optimizer resets and RNG state are checkpointed. Formal phases use up to 20 epochs with source validation; encoder remains frozen.")
    d.n("rep",1,0,"Shared feature extractor + generators","H,a -> representation r [B,128]","c,e [B,128]","Stage 1: all downstream parameters train\nPretrained encoder remains frozen",source_ref("DEAR/trainer.py","setup"),"train")
    d.n("cp",0,1,"Stage 1 / AdaIN cross perturbation","c,e [B,128]; permutation j [B]","cp,ep [B,128]","cp=alpha*c+(1-alpha)*AdaIN(e_j,c)\nep=beta*e+(1-beta)*AdaIN(c_j,e)",source_ref("DEAR/model.py","cross_perturb"),"train")
    d.n("super",0,2,"Cross-path supervised objectives","Dc(cp),Dc(ep) [B,2]","L_rep = L_auth + .4 L_event []","auth: CE(cp,y)+CE(ep,y_j)\nevent: CE(De(ep),d)+CE(De(cp),d_j)",source_ref("DEAR/trainer.py","step"),"train")
    d.n("freeze",2,1,"Stage 2 / freeze projections + heads","New clean c,e [B,128]","Only two generators train","Discriminators fixed and eval\nDisable their dropout during refinement",source_ref("DEAR/trainer.py","setup"),"train")
    d.n("refine",2,2,"Retention + cross-branch confusion","Dc(c/e) [B,2]; De(e/c) [B,Ds]","L_ref=.6 L_keep+.4 L_confuse []","keep: CE(Dc(c),y)+CE(De(e),d)\nconfuse: CE(Dc(e),yr)+CE(De(c),dr)",source_ref("DEAR/trainer.py","step"),"train")
    d.n("final",1,3,"Final-stage source selection","source validation predictions [N_val]","best checkpoint -> text inference","yr [B] uniform {0,1}\ndr [B] uniform {0,...,Ds-1}",source_ref("common/multistage.py","run_multistage"),"state")
    for a,b in [("rep","cp"),("cp","super"),("super","freeze"),("freeze","refine"),("refine","final")]:d.e(a,b,train=True)

    d=Diagram("mermaid","mermaid","MERMAID / Merged experts and probability mixture","MERMAID-encoder-controlled | zero-shot article-text inference | Ds experts", "The domain detector is an auxiliary training output, not a required domain-ID inference input. Frozen merged experts stay in eval mode; their dropout is disabled.")
    shared_input(d)
    d.n("pool",1,1,"Valid-token mean pooling","H [B,L,768]; a [B,L]","x [B,768]","Frozen controlled encoder features",source_ref("MERMAID/model.py","forward_from_hidden"))
    d.n("experts",0,2,"Ds independent merged experts","x [B,768]","expert probabilities P [B,Ds]","768->256/ReLU/Dropout .2\n256->128/ReLU->1; sigmoid",source_ref("MERMAID/model.py","Expert"))
    d.n("pregate",2,2,"Shared pre-gate network","x [B,768]","v [B,64]","768->1024/ReLU->1024/ReLU\n1024->64/ReLU",source_ref("MERMAID/model.py","Model"))
    d.n("gate",1,3,"Dense expert gate","v [B,64]","g [B,Ds]","Linear 64->Ds; softmax",source_ref("MERMAID/model.py","Model"))
    d.n("domain",2,3,"Auxiliary domain detector","v [B,64]","domain_logits [B,Ds]","Linear 64->Ds; domain CE in trainer",source_ref("MERMAID/model.py","Model"),"train")
    d.n("mix",1,4,"Probability mixture","g [B,Ds]; P [B,Ds]","p [B]; binary logit [B]","p=sum(g*P); clamp[1e-7,1-1e-7]\nlogit(p) for shared evaluation API",source_ref("MERMAID/model.py","forward_from_hidden"))
    for a,b in [("H","pool"),("pool","experts"),("pool","pregate"),("pregate","gate"),("pregate","domain"),("experts","mix"),("gate","mix")]:d.e(a,b,train=b=="domain")

    d=Diagram("mermaid_training","mermaid","MERMAID / Full expert-adapt-merge-gate lifecycle","Ds=8: 8 base + 56 adapt + merge + 2 gate stages = 66 trained stages (67 lifecycle entries)", "En-3 Ds=2: 2 base + 2 adapt + 2 gate = 6 trained stages, plus merge. All lineage is source-only. No target-trained expert is merged.")
    d.n("split",1,0,"Partition each source domain","source_train IDs and y,d","base_d / adapt_d disjoint subsets","Within domain x label, ~50/50\nSplit seed=2021; no source_val reuse",source_ref("MERMAID/trainer.py","MERMAIDTrainer"),"state")
    d.n("base",0,1,"Phase A / Ds base experts","x [16,768] from base_i","base_i state; logits [16]","Only expert i trains\nweighted BCE + 1e-5*L1",source_ref("MERMAID/trainer.py","step"),"train")
    d.n("adapt",2,1,"Phase B / ordered i -> j adaptation","restore base_i; x [16,768] adapt_j","adapt_i_j state; i != j","Ds*(Ds-1) independent adaptations\nReset from base_i for every j",source_ref("MERMAID/trainer.py","setup"),"train")
    d.n("merge",1,2,"Phase C / TIES parameter merge","base_j; {adapt_i_j}_{i!=j}","merged_j state; j=0..Ds-1","Task vectors relative to destination base_j\nK=35%; dis-mean; lambda=1",source_ref("MERMAID/trainer.py","merge"),"state")
    d.n("dom",0,3,"Phase D / domain pretraining","x [B,768]; domain d [B]","pre_gate and detector updated","CE(domain_logits,d) - .1*penalty\nExperts frozen/eval; gate frozen",source_ref("MERMAID/trainer.py","step"),"train")
    d.n("joint",2,3,"Phase E / joint gate optimization","p [B]; g,expert_prob [B,Ds]","pre_gate,detector,gate updated","BCE+1e-5*L1+.5*L_select+.1*CE_d\nMerged experts remain frozen/eval",source_ref("MERMAID/trainer.py","step"),"train")
    d.n("final",1,4,"Final checkpoint and text inference","Source validation -> best gate state","p_fake [B] on unseen domain text","L_select=mean(error*g\n +(1-error)*(1-g)); error=abs(y-P)",source_ref("common/multistage.py","run_multistage"),"state")
    for a,b in [("split","base"),("base","adapt"),("base","merge"),("adapt","merge"),("merge","dom"),("dom","joint"),("joint","final")]:d.e(a,b,train=b not in ("merge","final"))


def shape(value):
    from torch.nn.utils.rnn import PackedSequence
    if isinstance(value, PackedSequence):
        return dict(packed_data=list(value.data.shape), batch_sizes=list(value.batch_sizes.shape))
    if isinstance(value, torch.Tensor):
        return list(value.shape)
    if isinstance(value, (tuple,list)):
        return [shape(v) for v in value]
    if isinstance(value, dict):
        return {k:shape(v) for k,v in value.items()}
    return type(value).__name__


def audit_runtime():
    torch.set_num_threads(2)
    torch.manual_seed(2021)
    traces = {}
    for mid, folder in DIRECTORIES.items():
        cfg = yaml.safe_load((ROOT/folder/'configs/formal.yaml').read_text(encoding='utf-8'))
        model = build(cfg).cpu().eval()
        calls=[]; handles=[]
        for name,module in model.named_modules():
            if name and not list(module.children()):
                def hook(m, args, result, name=name):
                    calls.append(dict(module=name, type=type(m).__name__, input=shape(args), output=shape(result),
                                      parameters={n:list(p.shape) for n,p in m.named_parameters(recurse=False)}))
                handles.append(module.register_forward_hook(hook))
        h=torch.randn(2,17,768); a=torch.tensor([[1]*17,[1]*11+[0]*6])
        kw={}
        if mid in ('mdfend','m3fend'):kw['domain']=torch.tensor([0,1])
        if mid=='m3fend':
            kw['auxiliary']=torch.randn(2,222)
            model.memory.copy_(torch.nn.functional.normalize(torch.randn_like(model.memory),dim=-1))
        with torch.no_grad():
            out=model.forward_from_hidden(h,a,True,**kw)
            assert out.logits.shape==(2,) and torch.isfinite(out.logits).all()
            if mid=='eann_text':assert model.domain_head(out.aux['z']).shape==(2,cfg['num_domains'])
            if mid=='cirm_fnd':
                assert out.aux['mask'].shape==(2,17,1)
                assert out.aux['e'].shape==(2,5,320)
                for head,v in [(model.specific,out.aux['u']),(model.invariant,out.aux['c'])]:
                    assert head(v).shape==(2,cfg['num_domains'])
                lossmod=load_component(mid,'loss')
                pert=lossmod.perturb(out.aux,a,torch.tensor([1,0]),torch.full((2,1,1),.1))
                po=model.forward_from_hidden(pert,a,True)
                assert pert.shape==(2,17,768) and po.logits.shape==(2,)
                assert not pert.requires_grad
            if mid=='dear':
                cp,ep,idx=model.cross_perturb(out.aux['c'],out.aux['e'],torch.Generator().manual_seed(7))
                assert cp.shape==ep.shape==(2,128)
                assert model.event_discriminator(ep).shape==(2,cfg['num_domains'])
            if mid=='m3fend':assert out.aux['memory_feature'].shape==(2,990)
        phases=None
        if mid=='dear':
            trainer=load_component(mid,'trainer').DEARTrainer(cfg,None,torch.device('cpu'))
            phases={}
            for stage,_ in trainer.stages():
                trainer.setup(model,stage,{})
                phases[stage]=[n for n,p in model.named_parameters() if p.requires_grad]
            assert all(n.startswith(('content_generator.','event_generator.')) for n in phases['refinement'])
        if mid=='mermaid':
            class Data:pass
            data=Data();data.mapping={f'd{i}':i for i in range(cfg['num_domains'])}
            data.records=[dict(domain=d,class_id=y) for d in data.mapping for y in (0,1) for _ in range(4)]
            trainer=load_component(mid,'trainer').MERMAIDTrainer(cfg,data,torch.device('cpu'))
            stages=trainer.stages();ds=cfg['num_domains']
            assert len(stages)==ds+ds*(ds-1)+3
            phases={'ordered_stages':stages,'expert_parameter_count':sum(p.numel() for p in model.experts[0].parameters())}
            for stage in ('gate_domain','gate_joint'):
                trainer.setup(model,stage,{})
                model.train()
                phases[stage]=[n for n,p in model.named_parameters() if p.requires_grad]
                assert not any(e.training for e in model.experts)
        traces[mid]=dict(config=str((ROOT/folder/'configs/formal.yaml').relative_to(ROOT)),
                         cfg_dimensions={k:cfg[k] for k in ('h','num_domains','max_length','batch_size')},
                         total_head_parameters=sum(p.numel() for p in model.parameters()),
                         input={'H':[2,17,768],'a':[2,17]}, output=shape(out.logits),aux=shape(out.aux),
                         leaf_module_calls=calls,phases=phases)
        for handle in handles:handle.remove()
        del model
    # Actual alternate backbone path, not a renamed ERM diagram.
    for mid in ('vrex','groupdro'):
        cfg=yaml.safe_load((ROOT/DIRECTORIES[mid]/'configs/formal.yaml').read_text(encoding='utf-8'))
        cfg['backbone']='plain_moe';m=build(cfg).eval()
        with torch.no_grad():o=m.forward_from_hidden(torch.randn(2,17,768),torch.ones(2,17,dtype=torch.long))
        assert o.aux['e'].shape==(2,5,320)
        traces[mid]['alternate_backbone_check']=dict(backbone='plain_moe',aux=shape(o.aux),log_q=shape(m.log_q) if mid=='groupdro' else None)
    write_json(OUT/'SHAPE_AUDIT.json',dict(passed=True,device='cpu',threads=2,synthetic=True,
         purpose='module dimension/branch validation only; no real-data training or target-score access',models=traces))
    return traces


def wrap(text,width,font=MONO,size=13):
    result=[]
    for paragraph in text.splitlines():
        words=paragraph.split(' ');current=''
        for word in words:
            candidate=(current+' '+word).strip()
            if current and font.text_length(candidate,fontsize=size)>width:
                result.append(current);current=word
            else:current=candidate
        result.append(current)
    return result


def route(start, end, rectangles, width, height, used):
    step=10
    start=tuple(round(v/step) for v in start);end=tuple(round(v/step) for v in end)
    blocked=set()
    for x,y,w,h in rectangles:
        for xx in range(math.floor((x-6)/step),math.ceil((x+w+6)/step)+1):
            for yy in range(math.floor((y-6)/step),math.ceil((y+h+6)/step)+1):blocked.add((xx,yy))
    blocked.discard(start);blocked.discard(end)
    # Exempt the outward connector corridor adjacent to each port.
    for point in (start,end):
        for dx,dy in ((0,1),(0,-1),(1,0),(-1,0)):
            blocked.discard((point[0]+dx,point[1]+dy))
    q=[(0,0,start,-1)];dist={(start,-1):0};parent={};final=None
    while q:
        _,cost,p,direction=heapq.heappop(q)
        if cost!=dist.get((p,direction)):continue
        if p==end:final=(p,direction);break
        for k,(dx,dy) in enumerate(((0,1),(1,0),(0,-1),(-1,0))):
            n=(p[0]+dx,p[1]+dy)
            if n in blocked or not (2<=n[0]<=width//step-2 and 15<=n[1]<=height//step-3):continue
            cost2=cost+1+(0.5 if direction!=-1 and direction!=k else 0)+used.get(n,0)*.8
            state=(n,k)
            if cost2<dist.get(state,float('inf')):
                dist[state]=cost2;parent[state]=(p,direction)
                heapq.heappush(q,(cost2+abs(n[0]-end[0])+abs(n[1]-end[1]),cost2,n,k))
    if final is None:raise RuntimeError(f'Unroutable edge {start}->{end}')
    path=[];state=final
    while state in parent:path.append(state[0]);state=parent[state]
    path.append(start);path.reverse()
    for p in path:used[p]=used.get(p,0)+1
    points=[(x*step,y*step) for x,y in path]
    compact=[points[0]]
    for i in range(1,len(points)-1):
        if (points[i][0]-points[i-1][0],points[i][1]-points[i-1][1])!=(points[i+1][0]-points[i][0],points[i+1][1]-points[i][1]):compact.append(points[i])
    compact.append(points[-1]);return compact


def render_svg(d,index):
    width=1360;height=220+(max(n['row'] for n in d.nodes)+1)*280+100
    pieces=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#66768a"/></marker></defs>',
            f'<rect width="{width}" height="{height}" fill="#ffffff"/>',
            '<rect x="0" y="0" width="1360" height="8" fill="#177b66"/>']
    texts=[]
    def text(x,y,s,size=14,color='#24344b',font='Helvetica',bold=False):
        fontobj=MONO if font=='Courier' else SANS
        assert fontobj.text_length(s,fontsize=size)<width-80, s
        pieces.append(f'<text x="{x}" y="{y}" font-family="{font}" font-size="{size}" fill="{color}"'+(' font-weight="bold"' if bold else '')+f'>{html.escape(s)}</text>')
        texts.append((x,y,s,size))
    text(60,53,f'CODE ARCHITECTURE ATLAS     /     {index:02d}',13,'#167b64',bold=True)
    text(60,91,d.title,27,bold=True)
    for j,line in enumerate(wrap(d.subtitle,1240,SANS,15)):text(60,120+19*j,line,15,'#58677c')
    x=60
    for kind,label in [('input','Input / frozen encoder'),('model','Learned computation'),('train','Training only'),('reference','Required reference input'),('state','Persistent state')]:
        color,border=COLORS[kind];pieces.append(f'<rect x="{x}" y="164" width="12" height="12" rx="3" fill="{color}" stroke="{border}"/>');text(x+19,175,label,11,'#58677c');x+=247
    boxes={n['id']:(60+440*n['col'],220+280*n['row'],360,200) for n in d.nodes}
    used={};edge_routes=[];label_rects=[]
    fanout=collections.Counter(e['source'] for e in d.edges);fanin=collections.Counter(e['target'] for e in d.edges)
    outidx=collections.Counter();inidx=collections.Counter()
    for e in d.edges:
        a=boxes[e['source']];b=boxes[e['target']]
        oa=(outidx[e['source']]-(fanout[e['source']]-1)/2)*20;ia=(inidx[e['target']]-(fanin[e['target']]-1)/2)*20
        outidx[e['source']]+=1;inidx[e['target']]+=1
        if b[1]>a[1]:start=(a[0]+180+oa,a[1]+200);end=(b[0]+180+ia,b[1])
        elif b[1]<a[1]:start=(a[0]+180+oa,a[1]);end=(b[0]+180+ia,b[1]+200)
        elif b[0]>a[0]:start=(a[0]+360,a[1]+100+oa);end=(b[0],b[1]+100+ia)
        else:start=(a[0],a[1]+100+oa);end=(b[0]+360,b[1]+100+ia)
        points=route(start,end,list(boxes.values()),width,height,used)
        color='#b17a2b' if e['train'] else '#738396'
        points_str=' '.join(f'{x},{y}' for x,y in points)
        if e['train']:
            # Explicit dash segments and arrow triangles render identically in
            # browsers and MuPDF; SVG marker/dash support differs among engines.
            for p,q in zip(points,points[1:]):
                length=abs(q[0]-p[0])+abs(q[1]-p[1]);dx=(q[0]-p[0])/max(1,length);dy=(q[1]-p[1])/max(1,length)
                for offset in range(0,int(length),9):
                    endoff=min(length,offset+5)
                    pieces.append(f'<line x1="{p[0]+dx*offset}" y1="{p[1]+dy*offset}" x2="{p[0]+dx*endoff}" y2="{p[1]+dy*endoff}" stroke="{color}" stroke-width="1.7"/>')
        else:
            pieces.append(f'<polyline points="{points_str}" fill="none" stroke="{color}" stroke-width="1.7"/>')
        prev,endpt=points[-2:];length=abs(endpt[0]-prev[0])+abs(endpt[1]-prev[1]);dx=(endpt[0]-prev[0])/length;dy=(endpt[1]-prev[1])/length
        base=(endpt[0]-dx*10,endpt[1]-dy*10)
        triangle=[endpt,(base[0]-dy*4,base[1]+dx*4),(base[0]+dy*4,base[1]-dx*4)]
        pieces.append('<polygon points="'+' '.join(f'{x},{y}' for x,y in triangle)+f'" fill="{color}"/>')
        edge_routes.append(dict(**e,points=points))
        # Tensor dimensions live inside endpoint modules; route labels stay compact.
        if e['label']:
            lengths=[abs(p[0]-q[0])+abs(p[1]-q[1]) for p,q in zip(points,points[1:])]
            tw=SANS.text_length(e['label'],fontsize=11)+10
            for k in sorted(range(len(lengths)),key=lengths.__getitem__,reverse=True):
                p,q=points[k:k+2]
                xx=(p[0]+q[0])/2;yy=(p[1]+q[1])/2
                rect=fitz.Rect(xx-tw/2-3,yy-16,xx+tw/2+3,yy+5)
                obstacles=[fitz.Rect(x-2,y-2,x+w+2,y+h+2) for x,y,w,h in boxes.values()]+label_rects
                if any(rect.intersects(o) for o in obstacles):continue
                pieces.append(f'<rect x="{xx-tw/2}" y="{yy-14}" width="{tw}" height="17" rx="3" fill="white" opacity=".94"/>')
                text(xx-tw/2+5,yy-2,e['label'],11,color);label_rects.append(rect);break
    for n in d.nodes:
        x,y,w,h=boxes[n['id']];fill,border=COLORS[n['kind']]
        pieces.append(f'<g id="{n["id"]}"><title>{html.escape(n["source"]+": "+n["detail"])}</title><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{fill}" stroke="{border}" stroke-width="1.2"/>')
        title_size=min(16,(w-32)/SANS.text_length(n['title'],fontsize=1)*.95)
        text(x+16,y+26,n['title'],title_size,border,bold=True)
        yy=y+54
        body=['IN  '+n['input'],'OUT '+n['output']]+n['detail'].splitlines()
        for line in body:
            for sub in wrap(line,w-32,MONO,12.4):
                assert yy<y+h-28, (d.key,n['id'],body)
                text(x+16,yy,sub,12.4,'#24344b','Courier');yy+=19
        ref=n['source']
        if SANS.text_length(ref,fontsize=10)>w-32:
            ref=ref.replace('common/','common/\n')
        ref=ref.replace('\n','')
        text(x+16,y+h-12,ref,10,'#67758a')
        pieces.append('</g>')
    y=height-88
    for line in wrap(d.note,1240,SANS,13):text(60,y,line,13,'#58677c');y+=18
    text(60,height-24,'B=batch, L=token length, Ds=source domains. Node brackets are tensor shapes; [] is a scalar.',11,'#64748b')
    text(1100,height-24,f'Sheet {index:02d} / code-grounded',11,'#64748b')
    pieces.append('</svg>')
    return '\n'.join(pieces),dict(width=width,height=height,nodes=boxes,edges=edge_routes,text_count=len(texts))


def publish_documents(traces, source_identity):
    OUT.mkdir(parents=True,exist_ok=True)
    master=fitz.open();toc=[];qa=[];index=[]
    for i,d in enumerate(DIAGRAMS,1):
        folder=OUT/'shared' if d.model=='shared' else ROOT/DIRECTORIES[d.model]/'docs/diagrams'
        folder.mkdir(parents=True,exist_ok=True)
        svg,geometry=render_svg(d,i)
        path=folder/(d.key+'.svg');path.write_text(svg,encoding='utf-8')
        vector=fitz.open(stream=svg.encode(),filetype='svg')
        pdf=fitz.open(stream=vector.convert_to_pdf(),filetype='pdf')
        assert pdf.page_count==1
        # One high-quality vector PDF page per sheet, PNGs are only preview exports.
        master.insert_pdf(pdf);toc.append([1,d.title,i])
        pix=pdf[0].get_pixmap(matrix=fitz.Matrix(1,1),alpha=False)
        pix.save(folder/(d.key+'.png'))
        content=pdf[0].get_text()
        assert len(content)>200,(d.key,'missing SVG text')
        qa.append(dict(key=d.key,pdf_page=i,svg=str(path.relative_to(ROOT)),png=str((folder/(d.key+'.png')).relative_to(ROOT)),
                       extracted_characters=len(content),geometry=geometry))
        index.append(dict(key=d.key,model=d.model,title=d.title,subtitle=d.subtitle,note=d.note,
                          svg=os.path.relpath(path,OUT).replace('\\','/'),nodes=d.nodes,edges=d.edges))
    PDF.parent.mkdir(parents=True,exist_ok=True)
    master.set_toc(toc)
    master.set_metadata(dict(title='Code-grounded model architecture atlas',author='CIRM-FND experiment project',
                             subject='12 implemented models: tensor shapes, inference paths and training stages'))
    master.save(PDF,garbage=4,deflate=True)
    master.close()
    write_json(OUT/'diagrams.json',index)
    write_json(OUT/'RENDER_QA.json',dict(passed=True,sheets=len(qa),pages=qa,source_code_hash=source_identity))
    for mid,folder in DIRECTORIES.items():
        own=[d for d in DIAGRAMS if d.model==mid];t=traces[mid]
        lines=[f'# {folder} 真实代码框架图与张量维度','',f'训练源文件hash：`{source_identity}`。图对应当前实现；不会把论文理想结构替代真实代码。',
               '',f"配置维度：`{json.dumps(t['cfg_dimensions'])}`；下游参数量：**{t['total_head_parameters']:,}**，不含冻结encoder。",
               '', 'B 为逻辑batch；L 为实际padding后的Token长度（DG配置128，reference170）；h=768。Ds为源域数：Weibo21留一域8，En-3留一域2；MDFEND已知域D=9，M3FEND已知域D=3。B/L在代码中可变，不能把CPU核验B=2、L=17写成正式实验参数。',
               '', '图中蓝色=输入/冻结编码器，绿色=计算模块，橙色及虚线=训练专用路径，紫色=参考模型必需输入，灰色=持久状态。共享编码器和CNN细节见根目录docs/architecture/shared。',
               '', '“训练专用”表示该分支用于训练目标。当前DEAR forward仍计算e，MERMAID forward仍计算domain_logits；图没有声称代码已自动裁剪这些分支。预测概率通过sigmoid或概率混合得到，ModelOutput接口保存的是logit。',
               '', '本次只用CPU合成张量做shape核验，不进行新训练、不读取真实目标域模型分数。前向hook原始记录见根目录docs/architecture/SHAPE_AUDIT.json。']
        for d in own:
            lines += ['',f'## {d.title}','',d.note,'',f'![{d.title}](diagrams/{d.key}.svg)','',f'[PNG预览](diagrams/{d.key}.png) · [可编辑SVG](diagrams/{d.key}.svg)','',
                      '| 模块 | 输入 | 输出 | 实际计算 | 代码 |','|---|---|---|---|---|']
            for n in d.nodes:
                source=n['source'];path,line=(source.rsplit(':',1) if ':' in source else (source,''))
                link=os.path.relpath(ROOT/path,ROOT/folder/'docs').replace('\\','/') if (ROOT/path).exists() else None
                ref=f'[{source}]({link})' if link else source
                lines.append('| '+' | '.join([n['title'],n['input'],n['output'],n['detail'].replace('\n','；'),ref])+' |')
        lines += ['', '## 实际叶子模块前向核验','', '输入使用H=[2,17,768]、mask=[2,17]，第二条有效长度11。下表记录真实Python模块hook（同模块多次调用只展示第一次）；非模块算子详见上方张量流图。',
                  '', '| Python模块路径 | 类型 | 观测输入 | 观测输出 | 参数维度 |','|---|---|---|---|---|']
        seen=set()
        for c in t['leaf_module_calls']:
            if c['module'] in seen:continue
            seen.add(c['module'])
            lines.append('| '+' | '.join([c['module'],c['type'],json.dumps(c['input']),json.dumps(c['output']),json.dumps(c['parameters'])])+' |')
        if t['phases']:
            lines += ['', '## 实测阶段/可训练参数集合','', '```json',json.dumps(t['phases'],ensure_ascii=False,indent=2),'```']
        if mid=='dear':
            lines += ['', '备选 `dear_perturbation=gaussian` 是单列公开代码扰动对照，不是本图默认AdaIN：cp=c+noise[B,128]*std_B(e)[128]，ep=e+noise[B,128]*std_B(c)[128]。图示默认分支中alpha/beta为[B,1]，AdaIN逐样本在128特征轴上取均值和标准差，统计量为[B,1]，eps=1e-5。']
        (ROOT/folder/'docs/ARCHITECTURE.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        readme=ROOT/folder/'README.md'
        content=readme.read_text(encoding='utf-8')
        link='- [真实代码框架图、逐模块维度与前向核验](docs/ARCHITECTURE.md)'
        if link not in content:
            content=content.replace('- [逐公式说明]',link+'\n- [逐公式说明]',1)
            readme.write_text(content,encoding='utf-8')
    html_index(index,source_identity)
    readme=['# 十二模型真实代码框架图','',f'共{len(DIAGRAMS)}张矢量图。入口：[离线图册](index.html)；[PDF总册](../../output/pdf/model_architecture_atlas.pdf)。',
            '', '每个模型有独立ARCHITECTURE.md、SVG和PNG。复杂结构分总图、训练图、内部运算图。图上每个模块注明输入/输出维度和源码定位；文档附真实叶子模块hook表。','',
            '当前冻结训练代码保持不变；没有占用CUDA、修改模型、实验YAML或正在运行的campaign。CPU形状检查不是新smoke或原论文结果复现。','',
            '| 模型 | 实现与输入边界 | 维度/图文说明 |','|---|---|---|']
    reg=yaml.safe_load((ROOT/'configs/model_registry.yaml').read_text(encoding='utf-8'))
    for mid,folder in DIRECTORIES.items():readme.append(f"| {folder} | {reg[mid]['implementation_variant']} / {reg[mid]['input_scope']} | [ARCHITECTURE.md](../../{folder}/docs/ARCHITECTURE.md) |")
    readme += ['', '复核：SHAPE_AUDIT.json（CPU前向）、RENDER_QA.json（图页与边线路径）、SOURCE_MANIFEST.json（源码/配置身份）；重建脚本scripts/build_architecture_atlas.py。',
               '', '特别区别：CIRM混合专家特征；MERMAID混合专家概率；M3FEND是16专家产生50个LNN融合槽位，不是50独立CNN；DEAR使用768→128的本地可训练pooler且保留两阶段；MDFEND/M3FEND推理必须有已知域信息。']
    (OUT/'README.md').write_text('\n'.join(readme)+'\n',encoding='utf-8')


def html_index(index,identity):
    payload=json.dumps(index,ensure_ascii=False).replace('</','<\\/')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>真实代码模型框架图册</title>
<style>*{box-sizing:border-box}body{margin:0;background:#f2f5f7;color:#193249;font:15px system-ui,"Microsoft YaHei",sans-serif}header{background:#163c3b;color:white;padding:22px 30px}header h1{font-size:24px;margin:0 0 8px}header p{margin:0;color:#c8dedd}main{display:grid;grid-template-columns:285px 1fr;min-height:85vh}aside{padding:18px;background:white;border-right:1px solid #dbe3e7}button,a{font:inherit}nav button{display:block;width:100%;text-align:left;background:none;border:0;border-radius:6px;padding:10px;cursor:pointer;margin:3px 0;font-size:13px}nav button.active{background:#dcf0e8;color:#126953;font-weight:650}.toolbar{padding:16px 25px;display:flex;flex-wrap:wrap;gap:15px;align-items:center;background:white;position:sticky;top:0;z-index:1}.toolbar a{color:#1a655a}.canvas{padding:22px;overflow:auto;max-height:86vh}.canvas img{display:block;margin:auto;background:white;box-shadow:0 3px 18px #183b3b13;max-width:none}#caption{padding:14px 26px;margin:0;line-height:1.6}small{display:block;color:#617487;line-height:1.6}input{width:120px}a{color:#1a655a}@media(max-width:850px){main{display:block}nav{max-height:200px;overflow:auto}aside{border-right:0}.canvas{max-height:70vh}}@media print{aside,.toolbar,header{display:none}.canvas{max-height:none;overflow:visible;padding:0}.canvas img{width:100%!important}}</style>
<header><h1>十二模型 · 真实代码框架图册</h1><p>模块输入输出 / 张量维度 / 训练与推理边界 / 完整阶段</p></header><main><aside><a href="../../output/pdf/model_architecture_atlas.pdf">下载全部矢量PDF</a><p><small>B=batch；L=Token长度；h=768。DG最大长度128，参考模型170。图对应当前实现，不替代为论文理想结构。</small></p><nav id="nav"></nav><hr><a href="SHAPE_AUDIT.json">CPU形状核验JSON</a><p><a href="README.md">模型文档索引</a></p><small>训练源文件hash<br>IDENTITY</small></aside><section><div class="toolbar"><label>缩放 <input id="zoom" type="range" min="45" max="160" value="85"></label><span id="scale">85%</span><button id="fit">适合宽度</button><a id="svg" download>可编辑SVG</a><a id="png" download>PNG</a><a id="doc">逐模块维度表</a></div><p id="caption"></p><div class="canvas" id="canvas"><img id="figure" alt="模型模块与维度框架图"></div></section></main>
<script>const sheets=PAYLOAD;let selected=0;const nav=document.getElementById('nav'),fig=document.getElementById('figure'),zoom=document.getElementById('zoom');function resize(){fig.style.width=(1360*Number(zoom.value)/100)+'px';document.getElementById('scale').textContent=zoom.value+'%'}function show(i){selected=i;const s=sheets[i];fig.src=s.svg;document.getElementById('svg').href=s.svg;document.getElementById('png').href=s.svg.replace('.svg','.png');document.getElementById('doc').href=s.model==='shared'?'README.md':s.svg.replace(/diagrams\/[^/]+\.svg$/,'ARCHITECTURE.md');document.getElementById('caption').textContent=s.subtitle+' — '+s.note;[...nav.children].forEach((b,j)=>b.classList.toggle('active',i===j));location.hash=s.key;resize()}sheets.forEach((s,i)=>{const b=document.createElement('button');b.textContent=String(i+1).padStart(2,'0')+' / '+s.title;b.onclick=()=>show(i);nav.append(b)});zoom.oninput=resize;document.getElementById('fit').onclick=()=>{zoom.value=Math.max(45,Math.min(160,Math.floor((document.getElementById('canvas').clientWidth-44)/1360*100)));resize()};show(Math.max(0,sheets.findIndex(s=>s.key===location.hash.slice(1))));</script></html>'''
    (OUT/'index.html').write_text(page.replace('PAYLOAD',payload).replace('IDENTITY',identity),encoding='utf-8')


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    before=code_hash()
    sources=list((ROOT/'common').glob('*.py'))+[p for folder in DIRECTORIES.values() for p in (ROOT/folder).glob('*.py')]
    configs=[ROOT/folder/'configs/formal.yaml' for folder in DIRECTORIES.values()]
    configs += [ROOT/'pretrained'/lang/'config.json' for lang in ('zh','en')]
    configs += [ROOT/'configs/model_registry.yaml']
    source_hashes={p.relative_to(ROOT).as_posix():sha(p) for p in sources+configs}
    traces=audit_runtime()
    define_diagrams()
    assert len([d for d in DIAGRAMS if d.model!='shared' and d.key in DIRECTORIES])==12
    publish_documents(traces,before)
    assert code_hash()==before and all(sha(ROOT/p)==h for p,h in source_hashes.items())
    write_json(OUT/'SOURCE_MANIFEST.json',dict(created_local=datetime.datetime.now().astimezone().isoformat(),
                 training_code_hash=before,files=source_hashes,unchanged_after_generation=True,
                 generator_sha256=sha(Path(__file__)),model_count=12,diagram_count=len(DIAGRAMS),
                 cpu_only=True,formal_campaign_config_changed=False,pdf=str(PDF.relative_to(ROOT))))
    print(f'12 models, {len(DIAGRAMS)} diagrams, CPU shape checks passed; source/config hashes unchanged.')
    print(PDF)


if __name__=='__main__':main()
