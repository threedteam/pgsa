import math
import torch
import torch.nn as nn
import numpy as np

try:
    import pywt
    PYWT_AVAILABLE = True
except Exception:
    PYWT_AVAILABLE = False
    pywt = None


class MaxMinNormalization(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_min = x.min(dim=1, keepdim=True).values
        x_max = x.max(dim=1, keepdim=True).values
        return (x - x_min) / (x_max - x_min + self.eps)


class WaveletDenoising(nn.Module):
    def __init__(self, wavelet: str = 'db4', level: int = 3, threshold_mode: str = 'soft'):
        super().__init__()
        self.wavelet = wavelet
        self.level = level
        self.threshold_mode = threshold_mode

    def _estimate_threshold(self, detail_coeffs):
        sigma = np.median(np.abs(np.concatenate(detail_coeffs))) / 0.6745
        n = sum(len(c) for c in detail_coeffs)
        return sigma * np.sqrt(2 * np.log(n))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, channels = x.shape
        device = x.device
        denoised = torch.zeros_like(x)
        for b in range(batch_size):
            for c in range(channels):
                signal = x[b, :, c].cpu().numpy()
                coeffs = pywt.wavedec(signal, self.wavelet, level=self.level)
                detail_coeffs = coeffs[1:]
                threshold = self._estimate_threshold(detail_coeffs)
                denoised_coeffs = [coeffs[0]]
                for i in range(1, len(coeffs)):
                    denoised_coeffs.append(
                        pywt.threshold(coeffs[i], threshold, mode=self.threshold_mode)
                    )
                rec = pywt.waverec(denoised_coeffs, self.wavelet)
                if len(rec) != seq_len:
                    rec = rec[:seq_len]
                denoised[b, :, c] = torch.from_numpy(rec).to(device)
        return denoised


class PatchConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, dropout: float = 0.0):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False)
        self.bn = nn.BatchNorm1d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        if in_channels != out_channels or stride != 1:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(x)
        out = self.conv(x)
        out = self.bn(out)
        out = self.activation(out)
        out = self.dropout(out)
        return out + residual


class PatchConvEncoder(nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 128, out_dim: int = 256, num_blocks: int = 2, kernel_size: int = 3, dropout: float = 0.1):
        super().__init__()
        layers = []
        layers.append(PatchConvBlock(in_channels, hidden_channels, kernel_size, dropout=dropout))
        for _ in range(num_blocks - 1):
            layers.append(PatchConvBlock(hidden_channels, hidden_channels, kernel_size, dropout=dropout))
        self.blocks = nn.Sequential(*layers)
        self.projection = nn.Linear(hidden_channels, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.blocks(x)
        out = out.mean(dim=-1)
        out = self.projection(out)
        return out


class TemporalFeatureExtractor(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int, patch_length: int = 32, stride: int = 8, num_filters: int = 128, kernel_size: int = 3, num_patch_conv_blocks: int = 2, patch_conv_dropout: float = 0.1, wavelet_name: str = 'db4', wavelet_level: int = 3):
        super().__init__()
        self.patch_length = patch_length
        self.stride = stride
        self.normalize = MaxMinNormalization()
        self.wavelet_denoise = WaveletDenoising(wavelet=wavelet_name, level=wavelet_level)
        self.patch_conv = PatchConvEncoder(
            in_channels=input_dim, hidden_channels=num_filters, out_dim=hidden_dim,
            num_blocks=num_patch_conv_blocks, kernel_size=kernel_size, dropout=patch_conv_dropout,
        )

    def forward(self, x: torch.Tensor):
        batch_size, seq_len, input_dim = x.shape
        x_norm = self.normalize(x)
        x_norm = self.wavelet_denoise(x_norm)
        num_patches = (seq_len - self.patch_length) // self.stride + 1
        x_t = x_norm.permute(0, 2, 1)
        patches = x_t.unfold(dimension=2, size=self.patch_length, step=self.stride)
        patches = patches.permute(0, 2, 1, 3).reshape(batch_size * num_patches, input_dim, self.patch_length)
        features = self.patch_conv(patches)
        features = features.reshape(batch_size, num_patches, -1)
        return features
