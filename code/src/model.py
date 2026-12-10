"""Transformer задержек и скалярный оценщик SNR по комплексному CIR."""
import math
import torch
import torch.nn as nn

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.size(1)]


class PositionwiseConvFFN(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv1d(d_model, d_ff, kernel_size=1)
        self.conv2 = nn.Conv1d(d_ff, d_model, kernel_size=1)
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.transpose(1, 2)
        x = self.conv2(self.dropout(self.act(self.conv1(x))))
        return x.transpose(1, 2)


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = PositionwiseConvFFN(d_model, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x)
        x = self.norm1(x + self.dropout(attn_out))
        ffn_out = self.ffn(x)
        x = self.norm2(x + self.dropout(ffn_out))
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.enc_dec_attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.ffn = PositionwiseConvFFN(d_model, d_ff, dropout=dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, enc_out: torch.Tensor, tgt_mask: torch.Tensor = None) -> torch.Tensor:
        attn_out, _ = self.self_attn(x, x, x, attn_mask=tgt_mask)
        x = self.norm1(x + self.dropout(attn_out))
        enc_dec_out, _ = self.enc_dec_attn(query=x, key=enc_out, value=enc_out)
        x = self.norm2(x + self.dropout(enc_dec_out))
        ffn_out = self.ffn(x)
        x = self.norm3(x + self.dropout(ffn_out))
        return x


class MPDelayTransformer(nn.Module):
    def __init__(
        self,
        in_channels: int = 2,
        n_blocks: int = 4,
        n_heads: int = 4,
        d_m: int = 64,
        d_ff: int = 128,
        dropout: float = 0.1,
        use_snr: bool = False,
        noise_center: float = 0.0,
        noise_scale: float = 20.0
    ):
        super().__init__()
        self.d_m = d_m
        self.enc_input_conv = nn.Conv1d(in_channels, d_m, kernel_size=1)
        self.dec_input_conv = nn.Conv1d(1, d_m, kernel_size=1)
        self.pos_encoder = PositionalEncoding(d_m)
        self.pos_decoder = PositionalEncoding(d_m)
        
        self.encoder_blocks = nn.ModuleList([
            EncoderBlock(d_m, n_heads, d_ff, dropout) for _ in range(n_blocks)
        ])
        self.decoder_blocks = nn.ModuleList([
            DecoderBlock(d_m, n_heads, d_ff, dropout) for _ in range(n_blocks)
        ])
        
        self.output_conv = nn.Conv1d(d_m, 1, kernel_size=1)
        self.sigmoid = nn.Sigmoid()
        self.use_snr = use_snr
        if use_snr:
            if not math.isfinite(noise_center) or not math.isfinite(noise_scale) or noise_scale <= 0:
                raise ValueError('noise_center должен быть конечным, noise_scale > 0')
            self.register_buffer('noise_center', torch.tensor(float(noise_center)))
            self.register_buffer('noise_scale', torch.tensor(float(noise_scale)))
            self.noise_embedding = nn.Sequential(
                nn.Linear(1, d_m), nn.GELU(), nn.Linear(d_m, d_m))
            nn.init.zeros_(self.noise_embedding[-1].weight)
            nn.init.zeros_(self.noise_embedding[-1].bias)

    def generate_causal_mask(self, sz: int, device: torch.device) -> torch.Tensor:
        return torch.triu(torch.full((sz, sz), float('-inf'), device=device), diagonal=1)

    def encode(self, src, noise_level=None):
        enc_x = self.pos_encoder(self.enc_input_conv(src).transpose(1, 2))
        if noise_level is not None:
            if not self.use_snr:
                raise ValueError('условие SNR требует use_snr=True')
            level = torch.as_tensor(noise_level, device=enc_x.device, dtype=enc_x.dtype)
            batch = src.size(0)
            if level.ndim <= 2 and level.numel() == 1:
                level = level.reshape(1, 1).expand(batch, 1)
            elif level.ndim == 1 and level.shape == (batch,):
                level = level.unsqueeze(-1)
            elif level.ndim != 2 or level.shape != (batch, 1):
                raise ValueError('noise_level: скаляр, [batch] или [batch,1]')
            if not torch.isfinite(level).all():
                raise ValueError('SNR должен быть конечным')
            enc_x = enc_x + self.noise_embedding(
                (level - self.noise_center) / self.noise_scale).unsqueeze(1)
        for block in self.encoder_blocks:
            enc_x = block(enc_x)
        return enc_x

    def decode(self, tgt, enc_x):
        dec_x = self.pos_decoder(self.dec_input_conv(tgt.unsqueeze(1)).transpose(1, 2))
        mask = self.generate_causal_mask(tgt.size(1), tgt.device)
        for block in self.decoder_blocks:
            dec_x = block(dec_x, enc_x, tgt_mask=mask)
        return self.sigmoid(self.output_conv(dec_x.transpose(1, 2)).squeeze(1))

    def forward(self, src, tgt, noise_level=None):
        return self.decode(tgt, self.encode(src, noise_level))

    @torch.no_grad()
    def predict(self, src, max_len=50, threshold=0.95, scale_factor=1.0, noise_level=None):
        """Авторегрессионная генерация задержек одного канала до EOS."""
        if src.ndim != 3 or src.shape[0] != 1:
            raise ValueError('predict ожидает один канал [1,2,N]')
        if max_len < 1 or not 0 < threshold < 1:
            raise ValueError('нужны max_len >= 1 и 0 < threshold < 1')
        self.eval()
        enc_x = self.encode(src, noise_level)
        tgt = torch.zeros((1, 1), device=src.device)
        for _ in range(max_len):
            next_val = self.decode(tgt, enc_x)[:, -1:]
            if next_val.item() >= threshold:
                break
            tgt = torch.cat([tgt, next_val], dim=1)
        return tgt[0, 1:] * scale_factor

    def initialize_backbone(self, state_dict):
        """Инициализация условной модели весами Transformer без условия."""
        current = set(self.state_dict())
        condition = {k for k in current if k.startswith('noise_embedding.')
                     or k in ('noise_center', 'noise_scale')}
        supplied = set(state_dict)
        if supplied == current:
            return self.load_state_dict(state_dict, strict=True)
        if not self.use_snr or supplied != current - condition:
            raise ValueError('веса Transformer не соответствуют архитектуре')
        return self.load_state_dict(state_dict, strict=False)

    def train_noise_embedding_only(self):
        """Обучать эмбеддинг SNR при фиксированном Transformer."""
        if not self.use_snr:
            raise ValueError('требуется use_snr=True')
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith('noise_embedding.'))
        return self


class NoiseLevelEstimator(nn.Module):
    """Небольшая CNN: CIR [B,2,N] -> один скаляр SNR_dB на объект [B]."""

    def __init__(self, in_channels=2, width=16):
        super().__init__()
        self.in_channels = in_channels
        self.features = nn.Sequential(
            nn.Conv1d(in_channels, width, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.Conv1d(width, 2 * width, kernel_size=5, stride=2, padding=2),
            nn.GELU(),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Sequential(
            nn.Linear(2 * width, width), nn.GELU(), nn.Linear(width, 1),
        )

    def forward(self, src):
        if src.ndim != 3 or src.size(1) != self.in_channels or src.size(2) < 1:
            raise ValueError(f'ожидается CIR [batch,{self.in_channels},samples]')
        return self.head(self.features(src).squeeze(-1)).squeeze(-1)

