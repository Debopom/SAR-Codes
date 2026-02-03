import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
import os
import rasterio
from sklearn.model_selection import train_test_split
from scipy.ndimage import median_filter
from tqdm import tqdm

# ── CONFIG ─────────────────────────────────────────────────────────────────────
PATCH_SIZE    = (256, 256)
BATCH_SIZE    = 8
NUM_CLASSES   = 8
EPOCHS        = 50
LEARNING_RATE = 1e-4

DATA_ROOT = r'/kaggle/input/openearthmap-sar/train'
RGB_DIR = os.path.join(DATA_ROOT, 'rgb_images')
SAR_DIR = os.path.join(DATA_ROOT, 'sar_images')
LABEL_DIR = os.path.join(DATA_ROOT, 'labels')

MODEL_SAVE    = 'asanet_cmaf.pth'
device        = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Running on {device}")

# ── UTILITIES ──────────────────────────────────────────────────────────────────
def load_tif(path):
    with rasterio.open(path) as src:
        return np.squeeze(src.read()).astype(np.float32)

def compute_ndvi(rgb):
    return (rgb[2] - rgb[0]) / (rgb[2] + rgb[0] + 1e-6)

def compute_backscatter(sar):
    return np.log10(sar + 1e-6)

def process_sample(rgb_path, sar_path, label_path):
    rgb   = load_tif(rgb_path)
    sar   = load_tif(sar_path)
    label = load_tif(label_path).astype(np.int32)
    label = np.clip(label, 0, NUM_CLASSES - 1)
    lab_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
    lab_t = F.interpolate(lab_t, size=PATCH_SIZE, mode='nearest').squeeze().long()

    sar = median_filter(sar, size=3)
    ndvi = compute_ndvi(rgb)
    backscatter = compute_backscatter(sar)
    ndvi = np.nan_to_num(ndvi, 0.0, 1.0, -1.0)
    backscatter = np.nan_to_num(backscatter, 0.0, 1.0, -1.0)

    x_rgb = np.stack([rgb[0], rgb[1], rgb[2], ndvi], axis=0) / 255.0
    x_sar = np.stack([sar, backscatter], axis=0) / 255.0
    x_rgb = np.nan_to_num(x_rgb, 0.0, 1.0, 0.0)
    x_sar = np.nan_to_num(x_sar, 0.0, 1.0, 0.0)

    x_rgb_t = torch.from_numpy(x_rgb).unsqueeze(0)
    x_sar_t = torch.from_numpy(x_sar).unsqueeze(0)
    x_rgb_t = F.interpolate(x_rgb_t, size=PATCH_SIZE, mode='bilinear', align_corners=False).squeeze(0)
    x_sar_t = F.interpolate(x_sar_t, size=PATCH_SIZE, mode='bilinear', align_corners=False).squeeze(0)

    return x_rgb_t, x_sar_t, lab_t

# ── DATASET ────────────────────────────────────────────────────────────────────
class MultiModalDataset(Dataset):
    def __init__(self, rgb_paths, sar_paths, label_paths):
        self.rgb_paths, self.sar_paths, self.label_paths = rgb_paths, sar_paths, label_paths
    def __len__(self):
        return len(self.rgb_paths)
    def __getitem__(self, idx):
        return process_sample(self.rgb_paths[idx], self.sar_paths[idx], self.label_paths[idx])

# ── MODEL COMPONENTS ────────────────────────────────────────────────────────────
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(channels, channels//reduction,1,bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(channels//reduction, channels,1,bias=False)
        )
        self.sigmoid = nn.Sigmoid()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
    def forward(self, x):
        avg = self.fc(self.avg(x))
        mx  = self.fc(self.max(x))
        return self.sigmoid(avg+mx)

class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2,1,kernel_size,padding=kernel_size//2,bias=False)
        self.sigmoid = nn.Sigmoid()
    def forward(self, x):
        avg = x.mean(1,keepdim=True)
        mx,_= x.max(1,keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg,mx],1)))

class CrossModalityAttentionFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # multi-scale RGB
        self.rgb_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        # multi-scale SAR
        self.sar_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        # interaction
        self.rgb2sar = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar2rgb = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        # attention
        self.rgb_ca = ChannelAttention(channels)
        self.rgb_sa = SpatialAttention()
        self.sar_ca = ChannelAttention(channels)
        self.sar_sa = SpatialAttention()
        self.cross_ca= ChannelAttention(channels*2)
        self.cross_sa= SpatialAttention()
        # enhancement
        self.rgb_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
        self.sar_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
        # fusion + gating
        self.fuse = nn.Sequential(nn.Conv2d(channels*2,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                  nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.gate = nn.Sequential(nn.Conv2d(channels*2,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU(),
                                  nn.Conv2d(channels,2,1), nn.Sigmoid())
        self.dropout = nn.Dropout2d(0.1)
    def forward(self, rgb, sar):
        r1 = self.rgb_b1(rgb); r2 = self.rgb_b2(rgb); r3 = self.rgb_b3(rgb)
        s1 = self.sar_b1(sar); s2 = self.sar_b2(sar); s3 = self.sar_b3(sar)
        rm = self.rgb_agg(torch.cat([r1,r2,r3],1))
        sm = self.sar_agg(torch.cat([s1,s2,s3],1))
        rc = self.rgb2sar(rm); sc = self.sar2rgb(sm)
        r_att = rc * self.rgb_ca(rc) * self.rgb_sa(rc)
        s_att = sc * self.sar_ca(sc) * self.sar_sa(sc)
        re = rgb + self.dropout(self.rgb_en(r_att))
        se = sar + self.dropout(self.sar_en(s_att))
        cat = torch.cat([re,se],1)
        ca = self.cross_ca(cat); sa = self.cross_sa(cat)
        cat2 = cat * ca * sa
        g = self.gate(cat2)
        gr = re * g[:,0:1]
        gs = se * g[:,1:2]
        fused = self.fuse(torch.cat([gr,gs],1))
        return fused

class DeepEncoderBlock(nn.Module):
    def __init__(self, in_ch, out_ch, use_se=True):
        super().__init__()
        mid = out_ch//2
        self.conv1 = nn.Conv2d(in_ch, mid,3,padding=1); self.bn1 = nn.BatchNorm2d(mid)
        self.conv2 = nn.Conv2d(mid, mid,3,padding=1); self.bn2 = nn.BatchNorm2d(mid)
        self.conv3 = nn.Conv2d(mid, out_ch,3,padding=1); self.bn3 = nn.BatchNorm2d(out_ch)
        self.short = nn.Sequential()
        if in_ch!=out_ch:
            self.short = nn.Sequential(nn.Conv2d(in_ch,out_ch,1), nn.BatchNorm2d(out_ch))
        self.use_se = use_se
        if use_se:
            self.se = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                     nn.Conv2d(out_ch,out_ch//16,1), nn.ReLU(),
                                     nn.Conv2d(out_ch//16,out_ch,1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)
        self.drop = nn.Dropout2d(0.1)
    def forward(self, x):
        res = self.short(x)
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        if self.use_se:
            out = out * self.se(out)
        out = self.relu(out+res)
        return self.drop(out)

class ASANet(nn.Module):
    def __init__(self, num_classes=NUM_CLASSES):
        super().__init__()
        self.rgb1 = DeepEncoderBlock(4,64); self.rgb2 = DeepEncoderBlock(64,128); self.rgb3=DeepEncoderBlock(128,256)
        self.sar1 = DeepEncoderBlock(2,64); self.sar2 = DeepEncoderBlock(64,128); self.sar3=DeepEncoderBlock(128,256)
        self.pool = nn.MaxPool2d(2)
        self.rgb_ref= nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                    nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.sar_ref= nn.Sequential(nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU(),
                                    nn.Conv2d(256,256,3,padding=1), nn.BatchNorm2d(256), nn.ReLU())
        self.cmaf  = CrossModalityAttentionFusion(256)
        self.up1   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec1  = DeepEncoderBlock(256,128)
        self.up2   = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)
        self.dec2  = DeepEncoderBlock(128,64)
        self.dec3  = DeepEncoderBlock(64,32)
        self.dec4  = DeepEncoderBlock(32,16)
        self.head  = nn.Sequential(nn.Conv2d(16,32,3,padding=1), nn.BatchNorm2d(32), nn.ReLU(),
                                   nn.Conv2d(32,num_classes,1))
        for m in self.modules():
            if isinstance(m, nn.Conv2d): nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if isinstance(m, nn.BatchNorm2d): nn.init.constant_(m.weight,1); nn.init.constant_(m.bias,0)
    def forward(self, rgb, sar):
        r = self.pool(self.rgb2(self.pool(self.rgb1(rgb))))
        r = self.rgb_ref(self.rgb3(r))
        s = self.pool(self.sar2(self.pool(self.sar1(sar))))
        s = self.sar_ref(self.sar3(s))
        f = self.cmaf(r,s)
        x = self.dec1(self.up1(f))
        x = self.dec2(self.up2(x))
        x = self.dec3(x)
        x = self.dec4(x)
        return self.head(x)

# ── LOSS & METRICS ─────────────────────────────────────────────────────────────
class WeightedFocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0):
        super().__init__()
        if alpha is None:
            w = np.array([1/0.22,1/0.10,1/0.14,1/0.11,1/0.08,1/0.10,1/0.07,1/0.18])
            alpha = torch.FloatTensor(w / w.sum())
        self.register_buffer('alpha', alpha)
        self.gamma = gamma
    def forward(self, pred, tgt):
        tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
        ce = F.cross_entropy(pred, tgt, reduction='none')
        pt = torch.exp(-ce)
        a  = self.alpha.to(pred.device).gather(0, tgt.flatten()).view_as(tgt)
        return (a * (1-pt)**self.gamma * ce).mean()

class TverskyLoss(nn.Module):
    def __init__(self, alpha=0.7, beta=0.3, smooth=1e-6):
        super().__init__(); self.alpha,self.beta,self.smooth=alpha,beta,smooth
    def forward(self, pred, tgt):
        tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
        p = F.softmax(pred,dim=1)
        t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
        tp = (p*t).sum((2,3)); fn=(t*(1-p)).sum((2,3)); fp=((1-t)*p).sum((2,3))
        tv = (tp+self.smooth)/(tp+self.alpha*fn+self.beta*fp+self.smooth)
        return 1-tv.mean()

class ComboLoss(nn.Module):
    def __init__(self): super().__init__(); self.f=WeightedFocalLoss(); self.t=TverskyLoss()
    def forward(self,pred,tgt): return self.f(pred,tgt)+self.t(pred,tgt)

def dice_coefficient(pred, tgt, smooth=1e-6):
    tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
    p = F.softmax(pred,1); t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
    inter = (p*t).sum(); union = p.sum()+t.sum()
    return ((2*inter+smooth)/(union+smooth)).item()

def iou_coefficient(pred, tgt, smooth=1e-6):
    tgt = torch.clamp(tgt,0,NUM_CLASSES-1)
    p = F.softmax(pred,1); t = F.one_hot(tgt,NUM_CLASSES).permute(0,3,1,2).float()
    inter=(p*t).sum(); union=p.sum()+t.sum()-inter
    return ((inter+smooth)/(union+smooth)).item()

# ── PREPARE DATA ────────────────────────────────────────────────────────────────
rgb_files   = sorted([os.path.join(RGB_DIR,f) for f in os.listdir(RGB_DIR)   if f.endswith('.tif')])
sar_files   = sorted([os.path.join(SAR_DIR,f) for f in os.listdir(SAR_DIR)   if f.endswith('.tif')])
label_files = sorted([os.path.join(LABEL_DIR,f) for f in os.listdir(LABEL_DIR) if f.endswith('.tif')])

r_tr, r_tmp, s_tr, s_tmp, l_tr, l_tmp = train_test_split(rgb_files, sar_files, label_files, test_size=0.2, random_state=42)
r_val, r_te, s_val, s_te, l_val, l_te   = train_test_split(r_tmp, s_tmp, l_tmp, test_size=0.5, random_state=42)

train_loader = DataLoader(MultiModalDataset(r_tr, s_tr, l_tr), batch_size=BATCH_SIZE, shuffle=True,  num_workers=4)
val_loader   = DataLoader(MultiModalDataset(r_val,s_val,l_val), batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

# ── TRAIN & SAVE ────────────────────────────────────────────────────────────────
model     = ASANet().to(device)
criterion = ComboLoss().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-5)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=50, factor=0.5)

for epoch in range(1, EPOCHS+1):
    model.train()
    t_loss = t_d = t_i = 0
    for rgb, sar, tgt in tqdm(train_loader, desc=f"Epoch {epoch}/{EPOCHS} [Train]"):
        rgb,sar,tgt = rgb.to(device), sar.to(device), tgt.to(device)
        optimizer.zero_grad()
        out = model(rgb, sar)
        loss= criterion(out, tgt); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step()
        t_loss += loss.item()
        t_d    += dice_coefficient(out, tgt)
        t_i    += iou_coefficient(out, tgt)
    model.eval()
    v_loss = v_d = v_i = 0
    with torch.no_grad():
        for rgb, sar, tgt in tqdm(val_loader, desc=f"Epoch {epoch}/{EPOCHS} [ Val ]"):
            rgb,sar,tgt = rgb.to(device), sar.to(device), tgt.to(device)
            out= model(rgb, sar)
            loss= criterion(out, tgt)
            v_loss += loss.item()
            v_d    += dice_coefficient(out, tgt)
            v_i    += iou_coefficient(out, tgt)
    n_tr, n_v = len(train_loader), len(val_loader)
    print(f"Epoch {epoch:3d} | Train L:{t_loss/n_tr:.4f} D:{t_d/n_tr:.4f} I:{t_i/n_tr:.4f} | Val L:{v_loss/n_v:.4f} D:{v_d/n_v:.4f} I:{v_i/n_v:.4f}")
    scheduler.step(v_loss/n_v)

torch.save(model.state_dict(), MODEL_SAVE)
print(f"Model saved to {MODEL_SAVE}")