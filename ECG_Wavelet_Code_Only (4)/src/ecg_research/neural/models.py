"""Compact 2x2 residual/filter-bank x contrastive factorial models."""
import math
import torch
from torch import nn
from torch.nn import functional as F

class SincBank(nn.Module):
    def __init__(self):
        super().__init__()
        # Bounded, ordered edges: low=.1+94.9*sigmoid(a),high=low+(99.5-low)*sigmoid(b).
        low=torch.tensor([.5,8.,20.,40.]);high=torch.tensor([8.,20.,40.,95.])
        self.low_logits=nn.Parameter(torch.logit((low-.1)/94.9))
        self.width_logits=nn.Parameter(torch.logit((high-low)/(99.5-low)))
        self.register_buffer('time',torch.arange(-31,32,dtype=torch.float32)/400)
        self.register_buffer('window',torch.hamming_window(63,periodic=False))
    def kernels(self):
        low=.1+94.9*torch.sigmoid(self.low_logits);high=low+(99.5-low)*torch.sigmoid(self.width_logits)
        t=self.time[None,:];l=low[:,None];h=high[:,None]
        kernel=(2*h*torch.sinc(2*h*t)-2*l*torch.sinc(2*l*t))/400*self.window
        return kernel/kernel.square().sum(dim=-1,keepdim=True).sqrt().clamp_min(1e-12)
    def forward(self,x):
        weight=self.kernels().repeat(12,1).unsqueeze(1)
        return F.conv1d(x,weight,stride=8,padding=31,groups=12)

class Block(nn.Module):
    def __init__(self,a,b):
        super().__init__();self.c1=nn.Conv1d(a,b,7,stride=2,padding=3,bias=False);self.g1=nn.GroupNorm(4,b);self.c2=nn.Conv1d(b,b,7,padding=3,bias=False);self.g2=nn.GroupNorm(4,b);self.skip=nn.Conv1d(a,b,1,stride=2,bias=False)
    def forward(self,x):
        residual=self.g2(self.c2(F.relu(self.g1(self.c1(x)))))
        return F.relu(residual+self.skip(x))

class ECGNet(nn.Module):
    def __init__(self,kind):
        super().__init__()
        self.kind=kind
        self.stem=nn.Sequential(SincBank(),nn.Conv1d(48,16,1)) if kind in ['C','E'] else nn.Conv1d(12,16,63,stride=8,padding=31)
        self.body=nn.Sequential(Block(16,16),Block(16,24),Block(24,32))
        self.heads=nn.ModuleList([nn.Sequential(nn.Linear(64,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,16)) for _ in range(6)])
        self.classifiers=nn.ModuleList([nn.Linear(16,1) for _ in range(6)])
    def forward(self,x):
        z=self.body(F.relu(self.stem(x)));pooled=torch.cat([z.mean(dim=-1),z.std(dim=-1,unbiased=False)],dim=1)
        embedding=torch.stack([h(pooled) for h in self.heads],dim=1)
        logits=torch.cat([c(embedding[:,j]) for j,c in enumerate(self.classifiers)],dim=1)
        return logits,embedding

def losses(logits,embedding,y,weight,contrastive):
    known=y>=0;w=weight*known;raw=F.binary_cross_entropy_with_logits(logits,y.clamp_min(0),reduction='none')
    denom=w.sum(dim=0);num=(raw*w).sum(dim=0);usable=denom>0;bce=(num[usable]/denom[usable]).mean()
    sup=[]
    if contrastive:
        for j in range(6):
            ix=known[:,j];label=y[ix,j];z=F.normalize(embedding[ix,j],dim=-1,eps=1e-12);ww=weight[ix,j]
            if len(label)<3:continue
            mask=~torch.eye(len(label),device=y.device,dtype=torch.bool);positive=(label[:,None]==label[None,:])&mask
            # At least one same-status and one opposite-status partner required per anchor.
            eligible=(positive.sum(1)>0)&((label[:,None]!=label[None,:]).sum(1)>0)
            if not eligible.any():continue
            similarity=z@z.T/.1;logden=torch.logsumexp(similarity.masked_fill(~mask,-torch.inf),dim=1)
            per=logden-(similarity*positive).sum(1)/positive.sum(1).clamp_min(1)
            sup.append((per[eligible]*ww[eligible]).sum()/ww[eligible].sum())
    con=torch.stack(sup).mean() if sup else logits.sum()*0
    return bce+(.1*con if contrastive else 0),num,denom,con
