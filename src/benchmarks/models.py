"""Small spatial U-Net and a spatial U-Net with ConvLSTM at its bottleneck."""
import torch
from torch import nn
from torch.nn import functional as F


def block(a,b):
    return nn.Sequential(nn.Conv2d(a,b,3,padding=1),nn.ReLU(),
                         nn.Conv2d(b,b,3,padding=1),nn.ReLU())


class ConvLSTMCell(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.gates = nn.Conv2d(2*channels,4*channels,3,padding=1)

    def forward(self, x, state):
        h,c = state
        i,f,o,g = self.gates(torch.cat([x,h],1)).chunk(4,1)
        c = torch.sigmoid(f)*c + torch.sigmoid(i)*torch.tanh(g)
        return torch.sigmoid(o)*torch.tanh(c),c


class ForecastNet(nn.Module):
    def __init__(self, channels=43, width=16, temporal=False):
        super().__init__()
        self.temporal = temporal
        self.enc1,self.enc2,self.enc3 = block(channels,width),block(width,2*width),block(2*width,4*width)
        self.cell = ConvLSTMCell(4*width) if temporal else None
        self.dec2,self.dec1 = block(6*width,2*width),block(3*width,width)
        self.out = nn.Conv2d(width,1,1)

    def forward(self,x):
        if not self.temporal:
            x = x[:,-1:]
        state = None
        for day in x.unbind(1):
            a = self.enc1(day)
            b = self.enc2(F.avg_pool2d(a,2))
            z = self.enc3(F.avg_pool2d(b,2))
            if self.temporal:
                if state is None:
                    state = (torch.zeros_like(z),torch.zeros_like(z))
                state = self.cell(z,state)
                z = state[0]
        z = self.dec2(torch.cat([F.interpolate(z,size=b.shape[-2:],mode='bilinear',align_corners=False),b],1))
        z = self.dec1(torch.cat([F.interpolate(z,size=a.shape[-2:],mode='bilinear',align_corners=False),a],1))
        return self.out(z)


def loss_value(logits,y,valid,name):
    """Unweighted BCE; focal alpha=.75 gamma=2; soft Dice; Tversky .3/.7."""
    p = logits.sigmoid()
    if name in ('bce','focal'):
        value = F.binary_cross_entropy_with_logits(logits,y,reduction='none')
        if name == 'focal':
            pt = p*y+(1-p)*(1-y)
            value = value*(1-pt).square()*(.75*y+.25*(1-y))
        return (value*valid).sum()/valid.sum().clamp_min(1)
    tp = (p*y*valid).sum()
    fp = (p*(1-y)*valid).sum()
    fn = ((1-p)*y*valid).sum()
    if name == 'dice':
        return 1-(2*tp+1)/(2*tp+fp+fn+1)
    if name == 'tversky':
        return 1-(tp+1)/(tp+.3*fp+.7*fn+1)
    raise ValueError(name)
