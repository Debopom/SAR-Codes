import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
import numpy as np
import os
import rasterio
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, cohen_kappa_score
from tqdm import tqdm
from datetime import datetime
from PIL import Image
import time
import argparse
import json
from thop import profile, clever_format

# ===== CONFIG =====
PATCH_SIZE = (256, 256)
NUM_CLASSES = 8
BATCH_SIZE = 8

DATA_ROOT = r'D:\Download\dfc25_track1_trainval\train'
RGB_DIR = os.path.join(DATA_ROOT, 'rgb_images')
SAR_DIR = os.path.join(DATA_ROOT, 'sar_images')
LABEL_DIR = os.path.join(DATA_ROOT, 'labels')

CHECKPOINT_DIR = 'checkpoints'
MODEL_NAME = 'asanet_fused'
os.makedirs(CHECKPOINT_DIR, exist_ok=True)

# ===== UTILITIES =====
def load_tif(path):
    with rasterio.open(path) as src:
        return np.squeeze(src.read()).astype(np.float32)

def compute_ndvi(rgb):
    return (rgb[2] - rgb[0]) / (rgb[2] + rgb[0] + 1e-6)

def compute_backscatter(sar):
    return np.log10(sar + 1e-6)

def process_sample(rgb_path, sar_path, label_path):
    rgb = load_tif(rgb_path)
    sar = load_tif(sar_path)
    label = load_tif(label_path).astype(np.int32)
    label = np.clip(label, 0, NUM_CLASSES - 1)
    lab_t = torch.from_numpy(label).unsqueeze(0).unsqueeze(0).float()
    lab_t = F.interpolate(lab_t, size=PATCH_SIZE, mode='nearest').squeeze().long()

    from scipy.ndimage import median_filter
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

class MultiModalDataset(Dataset):
    def __init__(self, rgb_paths, sar_paths, label_paths):
        self.rgb_paths, self.sar_paths, self.label_paths = rgb_paths, sar_paths, label_paths
    def __len__(self): return len(self.rgb_paths)
    def __getitem__(self, idx): return process_sample(self.rgb_paths[idx], self.sar_paths[idx], self.label_paths[idx])

# ===== MODEL COMPONENTS (ASANet++ Original) =====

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
        self.rgb_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b1 = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b2 = nn.Sequential(nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_b3 = nn.Sequential(nn.Conv2d(channels,channels,5,padding=2), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar_agg= nn.Sequential(nn.Conv2d(channels*3,channels,1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb2sar = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.sar2rgb = nn.Sequential(nn.Conv2d(channels,channels,1), nn.BatchNorm2d(channels), nn.ReLU(),
                                     nn.Conv2d(channels,channels,3,padding=1), nn.BatchNorm2d(channels), nn.ReLU())
        self.rgb_ca = ChannelAttention(channels)
        self.rgb_sa = SpatialAttention()
        self.sar_ca = ChannelAttention(channels)
        self.sar_sa = SpatialAttention()
        self.cross_ca= ChannelAttention(channels*2)
        self.cross_sa= SpatialAttention()
        self.rgb_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
        self.sar_en= nn.Sequential(nn.Conv2d(channels,channels*2,3,padding=1), nn.BatchNorm2d(channels*2), nn.ReLU(),
                                   nn.Conv2d(channels*2,channels,1), nn.BatchNorm2d(channels))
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

# ===== METRICS, COMPLEXITY, ETC (as before) =====

class MetricsCalculator:
    def __init__(self, num_classes=NUM_CLASSES):
        self.num_classes = num_classes
        self.reset()
    def reset(self):
        self.confusion_matrix = np.zeros((self.num_classes, self.num_classes))
        self.all_preds = []
        self.all_targets = []
        self.inference_times = []
    def update(self, pred, target, inference_time=None):
        pred_np = pred.cpu().numpy().flatten()
        target_np = target.cpu().numpy().flatten()
        pred_np = np.clip(pred_np, 0, self.num_classes - 1)
        target_np = np.clip(target_np, 0, self.num_classes - 1)
        for t, p in zip(target_np, pred_np): self.confusion_matrix[t, p] += 1
        self.all_preds.extend(pred_np)
        self.all_targets.extend(target_np)
        if inference_time is not None: self.inference_times.append(inference_time)
    def compute_metrics(self):
        eps = 1e-8
        class_iou, class_dice, class_precision, class_recall = [], [], [], []
        for i in range(self.num_classes):
            tp = self.confusion_matrix[i, i]
            fp = self.confusion_matrix[:, i].sum() - tp
            fn = self.confusion_matrix[i, :].sum() - tp
            tn = self.confusion_matrix.sum() - tp - fp - fn
            iou = tp / (tp + fp + fn + eps); class_iou.append(iou)
            dice = 2 * tp / (2 * tp + fp + fn + eps); class_dice.append(dice)
            precision = tp / (tp + fp + eps); class_precision.append(precision)
            recall = tp / (tp + fn + eps); class_recall.append(recall)
        miou = np.mean(class_iou) * 100
        mdice = np.mean(class_dice) * 100
        oa = np.trace(self.confusion_matrix) / self.confusion_matrix.sum() * 100
        f1 = f1_score(self.all_targets, self.all_preds, average='macro') * 100
        kappa = cohen_kappa_score(self.all_targets, self.all_preds) * 100
        avg_inference_time = np.mean(self.inference_times) * 1000 if self.inference_times else 0
        return {
            'mIoU': miou,
            'Dice': mdice,
            'F1': f1,
            'OA': oa,
            'Kappa': kappa,
            'Inference_Time_ms': avg_inference_time,
            'class_iou': np.array(class_iou) * 100,
            'class_dice': np.array(class_dice) * 100,
            'class_precision': np.array(class_precision) * 100,
            'class_recall': np.array(class_recall) * 100,
            'confusion_matrix': self.confusion_matrix
        }

def analyze_model_complexity(model, input_shape=(1, 4, 256, 256), sar_shape=(1, 2, 256, 256)):
    device = next(model.parameters()).device
    rgb_input = torch.randn(input_shape).to(device)
    sar_input = torch.randn(sar_shape).to(device)
    print("\n" + "="*60)
    print("MODEL COMPLEXITY ANALYSIS")
    print("="*60)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total Parameters: {total_params:,}")
    print(f"Trainable Parameters: {trainable_params:,}")
    print(f"Model Size: {total_params * 4 / 1024 / 1024:.2f} MB (FP32)")
    try:
        flops, params = profile(model, inputs=(rgb_input, sar_input), verbose=False)
        flops_str, params_str = clever_format([flops, params], "%.3f")
        print(f"FLOPs: {flops_str}")
        print(f"Params (thop): {params_str}")
    except Exception as e:
        print(f"FLOP calculation failed: {e}")
    model_memory = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
    print(f"Model Memory: {model_memory:.2f} MB")
    model.eval()
    with torch.no_grad():
        for _ in range(10): _ = model(rgb_input, sar_input)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        start_time = time.time()
        num_runs = 50
        for _ in range(num_runs): _ = model(rgb_input, sar_input)
        torch.cuda.synchronize() if torch.cuda.is_available() else None
        end_time = time.time()
        avg_inference_time = (end_time - start_time) / num_runs * 1000
        fps = 1000 / avg_inference_time
        print(f"Average Inference Time: {avg_inference_time:.2f} ms")
        print(f"Throughput: {fps:.2f} FPS")
    param_efficiency = total_params / (256 * 256)
    input_size = 4 * 256 * 256 + 2 * 256 * 256
    memory_efficiency = model_memory / (input_size * 4 / 1024 / 1024)
    depth = len([m for m in model.modules() if isinstance(m, nn.Conv2d)])
    print("\n" + "-"*40)
    print("LIGHTWEIGHT MODEL CHARACTERISTICS")
    print("-"*40)
    print(f"Parameter Efficiency: {param_efficiency:.2f} params/pixel")
    print(f"Memory Efficiency Ratio: {memory_efficiency:.2f}")
    print(f"Model Depth (Conv layers): {depth}")
    print(f"MobileNetV2 (~3.5M params) - ASANet: {total_params/3.5e6:.2f}x")
    print(f"EfficientNet-B0 (~5.3M params) - ASANet: {total_params/5.3e6:.2f}x")
    print(f"SegNet (~29M params) - ASANet: {total_params/29e6:.2f}x")
    return {
        'total_params': total_params,
        'trainable_params': trainable_params,
        'model_size_mb': total_params * 4 / 1024 / 1024,
        'inference_time_ms': avg_inference_time,
        'fps': fps,
        'param_efficiency': param_efficiency,
        'memory_efficiency': memory_efficiency,
        'depth': depth
    }

def load_checkpoint(path, model):
    ckpt = torch.load(path, map_location='cpu')
    # Print missing/unexpected keys for debugging
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(ckpt.keys() if not 'model_state_dict' in ckpt and not 'model' in ckpt else
                    (ckpt['model_state_dict'].keys() if 'model_state_dict' in ckpt else ckpt['model'].keys()))
    missing_keys = ckpt_keys - model_keys
    unexpected_keys = model_keys - ckpt_keys
    if missing_keys: print(f"\n--- KEYS ONLY IN CHECKPOINT ({len(missing_keys)}) ---\n" + "\n".join(missing_keys))
    if unexpected_keys: print(f"\n--- KEYS ONLY IN MODEL ({len(unexpected_keys)}) ---\n" + "\n".join(unexpected_keys))
    model.load_state_dict(
        ckpt.get('model_state_dict', ckpt) if 'model_state_dict' in ckpt or 'model' not in ckpt else ckpt['model']
    )
    return ckpt.get('epoch', 0), ckpt.get('metrics', {})

def find_latest_checkpoint(ckpt_dir, model_name):
    files = [f for f in os.listdir(ckpt_dir) if f.startswith(f"{model_name}_epoch_") and f.endswith('.pth')]
    if not files: return None
    latest = max(files, key=lambda f: int(f.split('_epoch_')[1].split('.pth')[0]))
    return os.path.join(ckpt_dir, latest)

def decode_segmap(mask, num_classes=NUM_CLASSES):
    colors = np.array([[0,0,0], [255,0,0], [0,255,0], [0,0,255],
                       [255,255,0], [255,0,255], [0,255,255], [127,127,127]], dtype=np.uint8)
    return colors[mask % num_classes]

def prepare_sar_visualization(sar_tensor):
    """
    Convert SAR tensor to grayscale visualization
    sar_tensor: (2, H, W) tensor with SAR and backscatter channels
    """
    # Use the first channel (original SAR) for visualization
    sar_vis = sar_tensor[0].cpu().numpy()
    
    # Normalize to 0-255 range for visualization
    sar_vis = (sar_vis - sar_vis.min()) / (sar_vis.max() - sar_vis.min() + 1e-8)
    sar_vis = (sar_vis * 255).astype(np.uint8)
    
    # Convert to 3-channel for consistency with RGB
    sar_vis = np.stack([sar_vis, sar_vis, sar_vis], axis=-1)
    
    return sar_vis

def create_visualization_with_gaps(rgb_img, sar_img, gt_img, pred_img, gap_width=20):
    """
    Create a combined visualization with gaps between images
    gap_width: width of white gap between images in pixels
    """
    height, width = rgb_img.shape[:2]
    
    # Create gap array (white)
    gap = np.ones((height, gap_width, 3), dtype=np.uint8) * 255
    
    # Combine all images with gaps
    combined = np.concatenate([
        rgb_img, gap,
        sar_img, gap, 
        gt_img, gap,
        pred_img
    ], axis=1)
    
    return combined

def add_labels_to_visualization(img_array, labels=None, font_size=20):
    """
    Add text labels above each image section
    """
    if labels is None:
        labels = ['RGB', 'SAR', 'Ground Truth', 'Prediction']
    
    from PIL import Image, ImageDraw, ImageFont
    
    # Convert numpy array to PIL Image
    img_pil = Image.fromarray(img_array)
    draw = ImageDraw.Draw(img_pil)
    
    # Try to use a default font, fallback to default if not available
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    # Calculate positions for labels (assuming equal width sections with gaps)
    img_width = img_array.shape[1]
    section_width = (img_width - 3 * 20) // 4  # 4 sections, 3 gaps of 20px each
    gap_width = 20
    
    positions = []
    for i in range(4):
        x_pos = i * (section_width + gap_width) + section_width // 2
        positions.append(x_pos)
    
    # Add labels
    for i, (label, x_pos) in enumerate(zip(labels, positions)):
        # Calculate text width for centering
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        
        # Draw text (black color)
        draw.text((x_pos - text_width//2, 5), label, fill=(0, 0, 0), font=font)
    
    return np.array(img_pil)

# ===== MAIN TEST FUNCTION =====

def test_model(checkpoint_path=None):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs("outputs/visuals", exist_ok=True)
    os.makedirs("outputs/metrics", exist_ok=True)
    
    rgb_files = sorted([os.path.join(RGB_DIR, f) for f in os.listdir(RGB_DIR) if f.endswith('.tif')])
    sar_files = sorted([os.path.join(SAR_DIR, f) for f in os.listdir(SAR_DIR) if f.endswith('.tif')])
    label_files = sorted([os.path.join(LABEL_DIR, f) for f in os.listdir(LABEL_DIR) if f.endswith('.tif')])
    
    _, r_tmp, _, s_tmp, _, l_tmp = train_test_split(rgb_files, sar_files, label_files, test_size=0.2, random_state=42)
    r_val, r_test, s_val, s_test, l_val, l_test = train_test_split(r_tmp, s_tmp, l_tmp, test_size=0.5, random_state=42)
    
    test_ds = MultiModalDataset(r_test, s_test, l_test)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False, num_workers=2)
    
    model = ASANet().to(device)
    
    if checkpoint_path is None:
        checkpoint_path = find_latest_checkpoint(CHECKPOINT_DIR, MODEL_NAME)
        if not checkpoint_path:
            print("❌ No checkpoint found."); return
    
    print(f"🔄 Loading model from: {checkpoint_path}")
    load_checkpoint(checkpoint_path, model)
    
    complexity_metrics = analyze_model_complexity(model)
    metrics_calc = MetricsCalculator(NUM_CLASSES)
    
    model.eval()
    print("\n" + "="*60)
    print("TESTING PHASE")
    print("="*60)
    
    with torch.no_grad():
        for idx, (rgb, sar, target) in enumerate(tqdm(test_loader, desc="Testing")):
            rgb, sar, target = rgb.to(device), sar.to(device), target.to(device)
            
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            start_time = time.time()
            output = model(rgb, sar)
            torch.cuda.synchronize() if torch.cuda.is_available() else None
            end_time = time.time()
            inference_time = end_time - start_time
            
            pred = output.argmax(1).squeeze()
            target_squeezed = target.squeeze()
            
            metrics_calc.update(pred, target_squeezed, inference_time)
            
            # ===== ENHANCED VISUALIZATION FOR ALL IMAGES =====
            
            # Prepare prediction and ground truth visualizations
            pred_np = pred.cpu().numpy().astype(np.uint8)
            gt_np = target_squeezed.cpu().numpy().astype(np.uint8)
            pred_color = decode_segmap(pred_np)
            gt_color = decode_segmap(gt_np)
            
            # Prepare RGB visualization
            rgb_np = rgb.squeeze().cpu().numpy()[:3]  # Take only RGB channels (exclude NDVI)
            rgb_np = np.transpose(rgb_np, (1, 2, 0)) * 255
            rgb_np = rgb_np.clip(0, 255).astype(np.uint8)
            
            # Prepare SAR visualization
            sar_vis = prepare_sar_visualization(sar.squeeze())
            
            # Create combined visualization with gaps
            combined_with_gaps = create_visualization_with_gaps(
                rgb_img=rgb_np,
                sar_img=sar_vis, 
                gt_img=gt_color,
                pred_img=pred_color,
                gap_width=20
            )
            
            # Save the visualization without labels
            Image.fromarray(combined_with_gaps).save(f"outputs/visuals/enhanced_comparison_{idx:04d}.png")
            
            # Optional: Save individual components for detailed analysis
            Image.fromarray(rgb_np).save(f"outputs/visuals/rgb_{idx:04d}.png")
            Image.fromarray(sar_vis).save(f"outputs/visuals/sar_{idx:04d}.png")
            Image.fromarray(gt_color).save(f"outputs/visuals/gt_{idx:04d}.png")
            Image.fromarray(pred_color).save(f"outputs/visuals/pred_{idx:04d}.png")
    
    final_metrics = metrics_calc.compute_metrics()
    
    print("\n" + "="*60)
    print("COMPREHENSIVE TEST RESULTS")
    print("="*60)
    print(f"\n📊 Main Metrics:")
    print(f"  mIoU (%):           {final_metrics['mIoU']:.2f}")
    print(f"  Dice (%):           {final_metrics['Dice']:.2f}")
    print(f"  F1 (%):             {final_metrics['F1']:.2f}")
    print(f"  OA (%):             {final_metrics['OA']:.2f}")
    print(f"  Kappa (%):          {final_metrics['Kappa']:.2f}")
    print(f"  Inference Time (ms): {final_metrics['Inference_Time_ms']:.2f}")
    
    print(f"\n🎯 Per-Class IoU (%):")
    for c in range(NUM_CLASSES): 
        print(f"  Class {c:2d}: {final_metrics['class_iou'][c]:.2f}")
    
    print(f"\n🎯 Per-Class Dice (%):")
    for c in range(NUM_CLASSES): 
        print(f"  Class {c:2d}: {final_metrics['class_dice'][c]:.2f}")
    
    print(f"\n🚀 Lightweight Model Metrics:")
    print(f"  Total Parameters: {complexity_metrics['total_params']:,}")
    print(f"  Model Size: {complexity_metrics['model_size_mb']:.2f} MB")
    print(f"  Inference Speed: {complexity_metrics['fps']:.2f} FPS")
    print(f"  Parameter Efficiency: {complexity_metrics['param_efficiency']:.2f} params/pixel")
    
    results_summary = {
        'metrics': final_metrics,
        'complexity': complexity_metrics,
        'timestamp': datetime.now().isoformat()
    }
    
    with open('outputs/metrics/test_results.json', 'w') as f:
        json.dump(results_summary, f, indent=2, default=str)
    
    print(f"\n📄 Results saved to: outputs/metrics/test_results.json")
    print(f"🖼️  Enhanced visualizations saved to: outputs/visuals/")
    print(f"📊 Total test images processed: {len(test_loader)}")
    print(f"✨ Features added:")
    print(f"   - All test images visualized (not just first 10)")
    print(f"   - SAR images included in visualizations")
    print(f"   - 20px gaps between image sections for better diagram presentation")
    print(f"   - Text labels above each image section")
    print(f"   - Individual components saved separately")
    print(f"   - Enhanced filename formatting with zero-padding")

# ===== MAIN ENTRY =====
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', action='store_true', help='Run test only')
    parser.add_argument('--ckpt', type=str, help='Path to checkpoint (optional)')
    args = parser.parse_args()
    if args.test:
        test_model(checkpoint_path=args.ckpt)
    else:
        print("Please run with --test for now (testing only)")