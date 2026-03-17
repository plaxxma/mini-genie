import torch
import torch.nn as nn
import logging
import math
import os
import re
import glob as glob_module
from torch import Tensor
from torch.optim import AdamW
from torch.optim import Optimizer
from torch.nn.functional import mse_loss

from typing import Any, Tuple, Dict, Callable, Iterable, List
from itertools import zip_longest

from lightning import LightningModule

from genie.module.loss import GANLoss
from genie.module.loss import PerceptualLoss
from genie.module.quantization import LookupFreeQuantization
from genie.utils import default, exists

from genie.module.attention import SpaceTimeAttention

from pdb import set_trace as st

# ── File logger (writes structured logs without disturbing TQDM) ──────────
_LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'training_logs')
os.makedirs(_LOG_DIR, exist_ok=True)

_file_logger = logging.getLogger('genie.tokenizer')
_file_logger.setLevel(logging.INFO)
if not _file_logger.handlers:
    _fh = logging.FileHandler(os.path.join(_LOG_DIR, 'training.log'), mode='a')
    _fh.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s', datefmt='%Y-%m-%d %H:%M:%S'))
    _file_logger.addHandler(_fh)
    _file_logger.propagate = False  # Don't pollute stdout

OptimizerCallable = Callable[[Iterable], Optimizer]

# Representation-tokenizer encoder/decoder blueprints used by tests
REPR_TOK_ENC = (
    ('spacetime_downsample', {
        'in_channels' : 3,
        'kernel_size' : 3,
        'out_channels' : 512,
        'time_factor' : 1,
        'space_factor' : 4,
    }),
    ('space-time_attn', {
        'n_rep' : 8,
        'n_head': 8,
        'd_head': 64,
        'transpose' : True,
    }),
)

REPR_TOK_DEC = (
    ('space-time_attn', {
        'n_rep' : 8,
        'n_head': 8,
        'd_head': 64,
        'transpose' : True,
    }),
    ('depth2spacetime_upsample', {
        'in_channels' : 512,
        'kernel_size' : 3,
        'out_channels' : 3,
        'time_factor' : 1,
        'space_factor' : 4,
    })
)


def _build_from_blueprint(desc: Iterable[Tuple[str, Dict[str, Any]]], initial_in: int | None = None) -> nn.Sequential:
    """Very small blueprint interpreter used by unit tests to build
    a deterministic encoder/decoder pipeline. This keeps the tokenizer
    implementation simple so shapes are easy to follow.
    Supported ops: 'spacetime_downsample', 'space-time_attn', 'depth2spacetime_upsample'
    """
    modules: List[nn.Module] = []
    last_out = initial_in
    for name, cfg in desc:
        if name == 'spacetime_downsample':
            k = cfg.get('kernel_size', 3)
            t = cfg.get('time_factor', 1)
            s = cfg.get('space_factor', 1)
            in_ch = cfg.get('in_channels', last_out)
            out_ch = cfg.get('out_channels')
            # If previous module produced a different number of channels,
            # insert a 1x1 projection to match expected input channels.
            if last_out is not None and in_ch is not None and in_ch != last_out:
                modules.append(nn.Conv3d(last_out, in_ch, kernel_size=1))
            # Conv3d expects (C, T, H, W) ordering when input is (B, C, T, H, W)
            modules.append(
                nn.Conv3d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=(k, k, k),
                    stride=(t, s, s),
                    padding=((k - 1) // 2, (k - 1) // 2, (k - 1) // 2),
                )
            )
            last_out = out_ch
        elif name == 'space-time_attn':
            # Use SpaceTimeAttention; feed d_inp=last_out to keep LayerNorm dims consistent
            n_head = cfg.get('n_head', cfg.get('n_rep', 8))
            d_head = cfg.get('d_head', 64)
            transpose = cfg.get('transpose', False)
            # If last_out is None the attention will default its input dim
            modules.append(SpaceTimeAttention(n_head=n_head, d_head=d_head, d_inp=last_out, transpose=transpose))
            # SpaceTimeAttention advertises out_channels on instances
            last_out = modules[-1].out_channels
        elif name == 'depth2spacetime_upsample':
            k = cfg.get('kernel_size', 3)
            t = cfg.get('time_factor', 1)
            s = cfg.get('space_factor', 1)
            in_ch = cfg.get('in_channels', last_out)
            out_ch = cfg.get('out_channels')
            # Insert projection if previous output channels don't match expected in_ch
            if last_out is not None and in_ch is not None and in_ch != last_out:
                modules.append(nn.Conv3d(last_out, in_ch, kernel_size=1))
            # To exactly invert a previous stride=(t,s,s) downsample we set
            # output_padding = (t-1, s-1, s-1). With kernel k and padding=(k-1)//2
            # this yields output spatial size = input_size * stride.
            modules.append(
                nn.ConvTranspose3d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=(k, k, k),
                    stride=(t, s, s),
                    padding=((k - 1) // 2, (k - 1) // 2, (k - 1) // 2),
                    output_padding=(max(0, t - 1), max(0, s - 1), max(0, s - 1)),
                )
            )
            last_out = out_ch
        else:
            raise ValueError(f'Unsupported blueprint op: {name}')

    return nn.Sequential(*modules)


class VideoTokenizer(LightningModule):
    """Cleaner, blueprint-driven VideoTokenizer simplified for unit tests.

    This implementation avoids the project-specific `parse_blueprint`
    machinery and instead directly interprets a small set of ops.
    It's intentionally small so dimension flow is transparent during debugging.
    """

    def __init__(
        self,
        enc_desc: Iterable[Tuple[str, Dict[str, Any]]],
        dec_desc: Iterable[Tuple[str, Dict[str, Any]]],
        disc_kwargs: Dict[str, Any] = {},
        d_codebook: int = 10,
        n_codebook: int = 1,
        lfq_bias: bool = True,
        lfq_frac_sample: float = 1.,
        lfq_commit_weight: float = 0.25,
        lfq_entropy_weight: float = 0.1,
        lfq_diversity_weight: float = 1.,
        lfq_beta: float = 10.,
        optimizer: OptimizerCallable = AdamW,
        warmup_steps: int = 0,
        disc_lr: float = 4e-4,
        disc_steps: int = 1,
        gan_warmup_steps: int = 5000,
        perceptual_model: str = 'vgg16',
        perc_feat_layers: Iterable[str] = ('features.6', 'features.13', 'features.18', 'features.25'),
        gan_discriminate: str = 'frames',
        gan_frames_per_batch: int = 4,
        gan_loss_weight: float = 1.,
        perc_loss_weight: float = 1.,
        quant_loss_weight: float = 1.,
        ema_decay: float = 0.999,
        grad_accum_steps: int = 1,
    ) -> None:
        super().__init__()
        self.automatic_optimization = False  # Separate G/D optimization
        
        self.optimizer = optimizer
        self.warmup_steps = warmup_steps
        self.disc_lr = disc_lr
        self.disc_steps = disc_steps
        self.gan_warmup_steps = gan_warmup_steps
        self.ema_decay = ema_decay
        self.grad_accum_steps = grad_accum_steps
        
        # EMA state (initialized lazily on first update)
        self._ema_shadow: Dict[str, Tensor] = {}
        self._ema_backup: Dict[str, Tensor] = {}
        self._ema_initialized = False

        # Build encoder directly from the small blueprint language
        self.enc_layers = _build_from_blueprint(enc_desc, initial_in=None)

        # last encoder dim (channel count)
        last_enc_dim = [m.out_channels for m in self.enc_layers.modules() if hasattr(m, 'out_channels')][-1]

        # build decoder, letting the builder know encoder's output channels
        self.dec_layers = _build_from_blueprint(dec_desc, initial_in=last_enc_dim)

        # quant module
        self.quant = LookupFreeQuantization(
            codebook_dim=d_codebook,
            num_codebook=n_codebook,
            input_dim=last_enc_dim,
            use_bias=lfq_bias,
            frac_sample=lfq_frac_sample,
            commit_weight=lfq_commit_weight,
            entropy_weight=lfq_entropy_weight,
            diversity_weight=lfq_diversity_weight,
        )

        # expose hid channels for tests
        self.hid_channels = int(last_enc_dim)

        # losses
        self.perc_crit = PerceptualLoss(model_name=perceptual_model, feat_layers=perc_feat_layers, num_frames=gan_frames_per_batch) if perc_feat_layers else nn.Identity()
        self.gan_crit = GANLoss(discriminate=gan_discriminate, num_frames=gan_frames_per_batch, **disc_kwargs) if gan_loss_weight > 0 else nn.Identity()

        self.gan_loss_weight = gan_loss_weight
        self.perc_loss_weight = perc_loss_weight
        self.quant_loss_weight = quant_loss_weight
        self.lfq_beta = lfq_beta
        self.save_hyperparameters()
        # st()

    # Provide simple accessors used by `Genie` to obtain the
    # canonical encoder/decoder blueprints by name.
    def get_enc(self, name: str):
        if name == 'repr_tok':
            return REPR_TOK_ENC
        raise ValueError(f'Unknown encoder: {name}')

    def get_dec(self, name: str):
        if name == 'repr_tok':
            return REPR_TOK_DEC
        raise ValueError(f'Unknown decoder: {name}')

    def encode(self, video: Tensor, cond: Tensor | None = None) -> Tensor:
        # enc_layers is an nn.Sequential built from the small blueprint
        return self.enc_layers(video)

    def decode(self, quant: Tensor, cond: Tensor | None = None) -> Tensor:
        # dec_layers is an nn.Sequential built from the small blueprint
        decoded = self.dec_layers(quant)
        # Clamp needed because our simplified architecture lacks GroupNorm/ResidualBlocks
        # that would naturally bound outputs. Without this, GAN/Perceptual loss gets NaN.
        return torch.clamp(decoded, 0.0, 1.0)

    @torch.no_grad()
    def tokenize(self, video: Tensor, beta: float = 100., transpose: bool = True) -> Tuple[Tensor, Tensor]:
        self.eval()
        enc = self.encode(video)
        (quant_video, idxs), _ = self.quant(enc, beta=beta, transpose=transpose)
        self.train()
        return quant_video, idxs

    # ── EMA (Exponential Moving Average) ─────────────────────────────
    def _ema_trainable_names(self) -> set:
        """Return set of parameter names that should be tracked by EMA."""
        return {
            name for name, p in self.named_parameters()
            if p.requires_grad and 'gan_crit' not in name and 'perc_crit' not in name
        }

    @torch.no_grad()
    def _init_ema(self) -> None:
        """Initialize EMA shadow parameters from current model state."""
        self._ema_shadow = {}
        for name in self._ema_trainable_names():
            param = dict(self.named_parameters())[name]
            self._ema_shadow[name] = param.data.clone()
        self._ema_initialized = True
        _file_logger.info(
            f'[EMA] Initialized shadow params: {len(self._ema_shadow)} tensors, '
            f'decay={self.ema_decay}'
        )

    @torch.no_grad()
    def _update_ema(self) -> None:
        """Update EMA shadow: shadow = decay * shadow + (1-decay) * param."""
        if not self._ema_initialized:
            self._init_ema()
            return
        decay = self.ema_decay
        for name, param in self.named_parameters():
            if name in self._ema_shadow:
                shadow = self._ema_shadow[name]
                if shadow.device != param.device:
                    shadow = shadow.to(param.device)
                    self._ema_shadow[name] = shadow
                shadow.mul_(decay).add_(param.data, alpha=1 - decay)

    @torch.no_grad()
    def _apply_ema(self) -> None:
        """Swap model params with EMA shadow for validation/inference."""
        self._ema_backup = {}
        for name, param in self.named_parameters():
            if name in self._ema_shadow:
                self._ema_backup[name] = param.data.clone()
                shadow = self._ema_shadow[name]
                if shadow.device != param.device:
                    shadow = shadow.to(param.device)
                    self._ema_shadow[name] = shadow
                param.data.copy_(shadow)

    @torch.no_grad()
    def _restore_from_ema(self) -> None:
        """Restore original training params after EMA validation."""
        for name, param in self.named_parameters():
            if name in self._ema_backup:
                param.data.copy_(self._ema_backup[name])
        self._ema_backup = {}

    def on_save_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Save EMA shadow state into checkpoint."""
        if self._ema_initialized and self._ema_shadow:
            checkpoint['ema_shadow'] = {k: v.cpu() for k, v in self._ema_shadow.items()}

    def on_load_checkpoint(self, checkpoint: Dict[str, Any]) -> None:
        """Checkpoint 복원 시 LambdaLR의 lr_lambdas가 None으로 저장되는 문제 수정.
        
        LambdaLR은 lambda 함수를 pickle할 수 없어서 lr_lambdas=[None]으로 저장됨.
        복원 후 configure_optimizers에서 정의한 warmup+cosine lambda가 무시되고
        _last_lr 값(고정 lr)만 복원돼서 scheduler가 사실상 비활성화됨.
        
        해결: lr_schedulers state에서 _last_lr를 제거하여 
        새로 정의된 lambda 함수 기반으로 lr이 계산되도록 강제.
        """
        # ── EMA 복원 ─────────────────────────────────────────────────
        if 'ema_shadow' in checkpoint:
            self._ema_shadow = checkpoint['ema_shadow']
            self._ema_initialized = True
            _file_logger.info(
                f'[on_load_checkpoint] Restored EMA shadow state: '
                f'{len(self._ema_shadow)} tensors'
            )
        
        # ── LambdaLR 복원 ────────────────────────────────────────────
        if 'lr_schedulers' in checkpoint:
            for sched_state in checkpoint['lr_schedulers']:
                if sched_state.get('lr_lambdas') == [None]:
                    # _last_lr를 제거하면 LambdaLR이 lambda 함수로부터 lr을 재계산
                    sched_state.pop('_last_lr', None)
                    _file_logger.info(
                        f'[on_load_checkpoint] Cleared stale _last_lr from scheduler state. '
                        f'last_epoch={sched_state.get("last_epoch")} — '
                        f'warmup+cosine lambda will recompute lr from this step.'
                    )

    def on_fit_start(self) -> None:
        """학습 시작 시 전체 버전에서의 global best val_loss를 ModelCheckpoint에 주입.
        
        Lightning은 버전(dirpath)이 바뀌면 best_model_score를 초기화하므로,
        이전 버전의 best checkpoint 파일명에서 val_loss를 파싱해서
        ModelCheckpoint의 best_model_score를 업데이트한다.
        이로써 이전 버전보다 좋아질 때만 새 best checkpoint를 저장하게 됨.
        """
        try:
            from lightning.pytorch.callbacks import ModelCheckpoint
            
            # log_dir 탐색: trainer.log_dir → 직접 config에서 추출
            log_dir = self.trainer.log_dir or ''
            _file_logger.info(f'[on_fit_start] trainer.log_dir = {log_dir}')
            
            # log_dir은 보통 .../genie-tokenizer/version_XX 형태
            # 상위 2단계를 올라가서 genie-tokenizer 루트를 찾아야 함
            # 하지만 경로 구조가 다를 수 있으므로 fallback 포함
            search_roots = set()
            
            # 방법 1: trainer.log_dir 기반 (version_XX → genie-tokenizer)
            if log_dir and os.path.isdir(log_dir):
                parent = os.path.dirname(log_dir)  # genie-tokenizer/
                if os.path.isdir(parent):
                    search_roots.add(parent)
            
            # 방법 2: ModelCheckpoint의 현재 dirpath 기반
            for cb in self.trainer.callbacks:
                if isinstance(cb, ModelCheckpoint) and cb.dirpath:
                    # dirpath = .../version_XX/checkpoints/
                    ver_dir = os.path.dirname(cb.dirpath)  # version_XX/
                    parent = os.path.dirname(ver_dir)      # genie-tokenizer/
                    if os.path.isdir(parent):
                        search_roots.add(parent)
            
            # 방법 3: 하드코딩 fallback
            fallback = '/teamspace/lightning_storage/mini-genie/log/genie-tokenizer'
            if os.path.isdir(fallback):
                search_roots.add(fallback)
            
            _file_logger.info(f'[on_fit_start] search_roots = {search_roots}')
            
            # 모든 루트에서 best checkpoint 스캔
            val_loss_re = re.compile(r'val_loss=([0-9.]+)\.ckpt$')
            global_best = float('inf')
            global_best_path = None
            
            for root in search_roots:
                pattern = os.path.join(root, 'version_*/checkpoints/best-*.ckpt')
                ckpt_files = glob_module.glob(pattern)
                _file_logger.info(f'[on_fit_start] glob({pattern}) → {len(ckpt_files)} files')
                for f in ckpt_files:
                    m = val_loss_re.search(os.path.basename(f))
                    if m:
                        v = float(m.group(1))
                        if v < global_best:
                            global_best = v
                            global_best_path = f
            
            if global_best_path is not None:
                for cb in self.trainer.callbacks:
                    if isinstance(cb, ModelCheckpoint):
                        cb.best_model_score = torch.tensor(global_best)
                        cb.best_model_path = global_best_path
                        _file_logger.info(
                            f'[on_fit_start] Injected global best into ModelCheckpoint: '
                            f'val_loss={global_best:.4f}, path={global_best_path}'
                        )
                        print(f'[GlobalBest] Restored best val_loss={global_best:.4f} from {global_best_path}')
            else:
                _file_logger.info('[on_fit_start] No previous best checkpoint found.')
                print('[GlobalBest] No previous best checkpoint found.')
        except Exception as e:
            _file_logger.warning(f'[on_fit_start] Failed to inject global best: {e}')
            import traceback
            _file_logger.warning(traceback.format_exc())

    def forward(
        self,
        video : Tensor,
        beta : float = 100.,
        transpose : bool = True,
    ) -> Tuple[Tensor, Tensor]:
        """Reconstruct video: encode → quantize → decode.
        
        Returns (rec_video, quant_loss). GAN/perceptual losses are computed
        separately in training_step for proper G/D optimization.
        """
        enc_video = self.encode(video)
        
        # Use fp32 for quantization to prevent NaN in mixed precision
        with torch.amp.autocast('cuda', enabled=False):
            (quant_video, idxs), quant_loss = self.quant(enc_video.float(), beta=beta, transpose=transpose)
            quant_video = quant_video.to(enc_video.dtype)
        
        rec_video = self.decode(quant_video)
        
        return rec_video, quant_loss
    
    # * Lightning core functions
    
    def _compute_adaptive_weight(self, rec_loss: Tensor, gen_loss: Tensor) -> Tensor:
        """VQGAN-style adaptive weight: λ = ||∇_L(rec)|| / (||∇_L(GAN)|| + ε)
        
        Balances reconstruction and GAN gradients at the last decoder layer,
        preventing GAN from dominating or becoming irrelevant.
        """
        last_layer_weight = None
        for m in reversed(list(self.dec_layers.modules())):
            if hasattr(m, 'weight') and m.weight is not None and m.weight.requires_grad:
                last_layer_weight = m.weight
                break
        
        if last_layer_weight is None:
            return rec_loss.new_tensor(self.gan_loss_weight)
        
        try:
            rec_grads = torch.autograd.grad(rec_loss, last_layer_weight, retain_graph=True)[0]
            gen_grads = torch.autograd.grad(gen_loss, last_layer_weight, retain_graph=True)[0]
            
            d_weight = torch.norm(rec_grads) / (torch.norm(gen_grads) + 1e-6)
            d_weight = torch.clamp(d_weight, 0.0, 1e4).detach()
            return d_weight * self.gan_loss_weight
        except RuntimeError:
            return rec_loss.new_tensor(self.gan_loss_weight)
    
    def training_step(self, batch : Tensor, batch_idx : int) -> None:
        # ── Optimizer / scheduler unpacking (GAN on/off aware) ────────
        _opts = self.optimizers()
        if isinstance(_opts, (list, tuple)) and len(_opts) == 2:
            gen_opt, disc_opt = _opts
        else:
            gen_opt = _opts if not isinstance(_opts, (list, tuple)) else _opts[0]
            disc_opt = None  # GAN disabled: no discriminator optimizer
        
        gen_sched = None
        _scheds = self.lr_schedulers()
        if _scheds is not None:
            gen_sched = _scheds[0] if isinstance(_scheds, (list, tuple)) else _scheds
        
        # ═══ Shared forward pass ═══════════════════════════════════════
        rec_video, quant_loss = self(batch)
        rec_loss = mse_loss(rec_video, batch)
        perc_loss = self.perc_crit(rec_video, batch) if self.perc_loss_weight > 0 else batch.new_tensor(0.0)
        
        gan_active = (self.global_step >= self.gan_warmup_steps) and (self.gan_loss_weight > 0) and (disc_opt is not None)
        
        # ═══ D step: Discriminator learns to distinguish real vs fake ═
        if gan_active:
            for _ in range(self.disc_steps):
                disc_opt.zero_grad()
                dis_loss = self.gan_crit(rec_video.detach(), batch, train_gen=False)
                self.manual_backward(dis_loss)
                self.clip_gradients(disc_opt, gradient_clip_val=1.0, gradient_clip_algorithm='norm')
                disc_opt.step()
        else:
            dis_loss = batch.new_tensor(0.0)
        
        # ═══ G step: Generator learns to fool the (updated) D ═════════
        # ── Gradient accumulation: zero_grad at start of window ──────
        if batch_idx % self.grad_accum_steps == 0:
            gen_opt.zero_grad()
        
        if gan_active:
            gen_loss = self.gan_crit(rec_video, batch, train_gen=True)
            adaptive_w = self._compute_adaptive_weight(rec_loss, gen_loss)
            g_loss = rec_loss \
                + gen_loss * adaptive_w \
                + perc_loss * self.perc_loss_weight \
                + (quant_loss * self.quant_loss_weight if exists(quant_loss) else 0)
        else:
            gen_loss = batch.new_tensor(0.0)
            adaptive_w = batch.new_tensor(0.0)
            g_loss = rec_loss \
                + perc_loss * self.perc_loss_weight \
                + (quant_loss * self.quant_loss_weight if exists(quant_loss) else 0)
        
        # ── NaN / Inf guard ──────────────────────────────────────────
        if not torch.isfinite(g_loss):
            _file_logger.error(
                f'NaN/Inf g_loss at epoch {self.current_epoch}, '
                f'step {self.global_step}, batch_idx {batch_idx}. '
                f'rec={rec_loss.item():.4f}, gen={gen_loss.item():.4f}, '
                f'dis={dis_loss.item():.4f}, perc={perc_loss.item():.4f}, '
                f'adaptive_w={adaptive_w.item() if torch.is_tensor(adaptive_w) else adaptive_w}'
            )
            if gen_sched is not None:
                gen_sched.step()
            return
        
        # ── Backward with accumulation scaling ───────────────────────
        self.manual_backward(g_loss / self.grad_accum_steps)
        
        # ── LR scheduler: advance every batch (independent of accumulation) ──
        if gen_sched is not None:
            gen_sched.step()
        
        # ── Optimizer step + EMA update at accumulation boundary ─────
        should_step = (batch_idx + 1) % self.grad_accum_steps == 0
        if should_step:
            self.clip_gradients(gen_opt, gradient_clip_val=1.0, gradient_clip_algorithm='norm')
            gen_opt.step()
            if self.ema_decay > 0:
                self._update_ema()
        
        # ═══ Logging ══════════════════════════════════════════════════
        self.log_dict(
            {
                'train_loss'      : g_loss,
                'train_rec_loss'  : rec_loss,
                'train_gen_loss'  : gen_loss,
                'train_dis_loss'  : dis_loss,
                'train_perc_loss' : perc_loss,
                'train_quant_loss': quant_loss if exists(quant_loss) else 0,
                'train_adaptive_w': adaptive_w if torch.is_tensor(adaptive_w) else 0,
            },
            logger=True,
            on_step=True,
            sync_dist=True,
        )
        
        # Progress bar
        self.log('loss', g_loss, prog_bar=True, on_step=True, sync_dist=True)
        self.log('rec', rec_loss, prog_bar=True, on_step=True, sync_dist=True)
        # LR 모니터링
        current_lr = gen_opt.param_groups[0]['lr']
        self.log('lr', current_lr, prog_bar=True, on_step=True, sync_dist=True)
        if gan_active:
            self.log('gen', gen_loss, prog_bar=True, on_step=True, sync_dist=True)
            self.log('d_loss', dis_loss, prog_bar=True, on_step=True, sync_dist=True)
            self.log('d_w', adaptive_w if torch.is_tensor(adaptive_w) else 0, prog_bar=True, on_step=True, sync_dist=True)
        if self.perc_loss_weight > 0:
            self.log('perc', perc_loss, prog_bar=True, on_step=True, sync_dist=True)
        if exists(quant_loss):
            self.log('quant', quant_loss, prog_bar=True, on_step=True, sync_dist=True)
        
        # ── Periodic GPU memory logging (every 200 steps) ────────────
        if self.global_step % 200 == 0:
            mem_alloc = torch.cuda.memory_allocated() / 1024**3
            mem_reserved = torch.cuda.memory_reserved() / 1024**3
            _file_logger.info(
                f'[Step {self.global_step}] GPU mem: {mem_alloc:.2f}GB allocated, '
                f'{mem_reserved:.2f}GB reserved'
            )
        
        # ── GAN-off verification: check no gradient leaks into disc ──
        if not gan_active and self.global_step % 1000 == 0:
            leaked = []
            for name, p in self.named_parameters():
                if 'gan_crit' in name and p.grad is not None and p.grad.abs().sum() > 0:
                    leaked.append(name)
            if leaked:
                _file_logger.warning(f'[GAN-OFF LEAK] Unexpected grads on: {leaked}')
            else:
                _file_logger.info(f'[Step {self.global_step}] GAN-off verified: no disc gradients')
    
    def on_validation_start(self) -> None:
        """Swap model weights with EMA shadow for validation."""
        if self.ema_decay > 0 and self._ema_initialized:
            self._apply_ema()
            _file_logger.info(
                f'[Step {self.global_step}] Applied EMA weights for validation '
                f'(decay={self.ema_decay}, {len(self._ema_shadow)} params)'
            )

    def validation_step(self, batch : Tensor, batch_idx : int) -> Tensor:
        """Validation: compute all losses for monitoring (no gradient updates)."""
        rec_video, quant_loss = self(batch)
        rec_loss = mse_loss(rec_video, batch)
        perc_loss = self.perc_crit(rec_video, batch) if self.perc_loss_weight > 0 else batch.new_tensor(0.0)
        
        if self.gan_loss_weight > 0:
            gen_loss = self.gan_crit(rec_video, batch, train_gen=True)
            dis_loss = self.gan_crit(rec_video, batch, train_gen=False)
        else:
            gen_loss = batch.new_tensor(0.0)
            dis_loss = batch.new_tensor(0.0)
        
        loss = rec_loss \
            + gen_loss * self.gan_loss_weight \
            + dis_loss * self.gan_loss_weight \
            + perc_loss * self.perc_loss_weight \
            + (quant_loss * self.quant_loss_weight if exists(quant_loss) else 0)
        
        self.log_dict(
            {
                'val_loss': loss,
                'val_rec_loss'  : rec_loss,
                'val_gen_loss'  : gen_loss,
                'val_dis_loss'  : dis_loss,
                'val_perc_loss' : perc_loss,
                'val_quant_loss': quant_loss if exists(quant_loss) else 0,
            },
            on_step=False,
            on_epoch=True,
            logger=True,
            sync_dist=True,
        )
        
        return loss
    
    def on_train_epoch_end(self) -> None:
        outs = self.trainer.logged_metrics
        epoch = self.trainer.current_epoch
        train_loss = outs.get('train_loss', float('nan'))
        train_rec = outs.get('train_rec_loss', float('nan'))
        train_quant = outs.get('train_quant_loss', float('nan'))
        
        train_perc = outs.get('train_perc_loss', float('nan'))
        
        # GAN loss 출력 (GAN loss weight가 0보다 클 때만)
        if self.gan_loss_weight > 0:
            train_gen = outs.get('train_gen_loss', float('nan'))
            train_dis = outs.get('train_dis_loss', float('nan'))
            train_dw = outs.get('train_adaptive_w', float('nan'))
            msg = (f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | "
                   f"Rec: {train_rec:.4f} | "
                   f"Gen: {train_gen:.4f} | "
                   f"Dis: {train_dis:.4f} | "
                   f"Perc: {train_perc:.4f} | "
                   f"Quant: {train_quant:.4f} | "
                   f"d_w: {train_dw:.4f}")
            print(f"\n{msg}")
            _file_logger.info(msg)
            
            # ── GAN health monitoring ────────────────────────────────
            gen_val = float(train_gen) if torch.is_tensor(train_gen) else train_gen
            dis_val = float(train_dis) if torch.is_tensor(train_dis) else train_dis
            dw_val = float(train_dw) if torch.is_tensor(train_dw) else train_dw
            if abs(gen_val) > 50 or abs(dis_val) > 50:
                _file_logger.warning(
                    f'GAN loss elevated at epoch {epoch}: '
                    f'Gen={gen_val:.4f}, Dis={dis_val:.4f}, d_w={dw_val:.4f}'
                )
        else:
            msg = (f"[Epoch {epoch}] Train Loss: {train_loss:.4f} | "
                   f"Rec: {train_rec:.4f} | "
                   f"Perc: {train_perc:.4f} | "
                   f"Quant: {train_quant:.4f}")
            print(f"\n{msg}")
            _file_logger.info(msg)
        
        # ── GPU memory snapshot at epoch boundary ────────────────────
        if torch.cuda.is_available():
            mem_alloc = torch.cuda.memory_allocated() / 1024**3
            mem_reserved = torch.cuda.memory_reserved() / 1024**3
            mem_max = torch.cuda.max_memory_allocated() / 1024**3
            _file_logger.info(
                f'[Epoch {epoch} end] GPU: {mem_alloc:.2f}GB alloc, '
                f'{mem_reserved:.2f}GB reserved, {mem_max:.2f}GB peak'
            )

    def on_validation_epoch_end(self) -> None:
        outs = self.trainer.logged_metrics
        epoch = self.trainer.current_epoch
        val_loss = outs.get('val_loss', float('nan'))
        val_rec = outs.get('val_rec_loss', float('nan'))
        val_quant = outs.get('val_quant_loss', float('nan'))
        
        val_perc = outs.get('val_perc_loss', float('nan'))
        
        # GAN loss 출력 (GAN loss weight가 0보다 클 때만)
        if self.gan_loss_weight > 0:
            val_gen = outs.get('val_gen_loss', float('nan'))
            val_dis = outs.get('val_dis_loss', float('nan'))
            msg = (f"[Epoch {epoch}] Val Loss: {val_loss:.4f} | "
                   f"Rec: {val_rec:.4f} | "
                   f"Gen: {val_gen:.4f} | "
                   f"Dis: {val_dis:.4f} | "
                   f"Perc: {val_perc:.4f} | "
                   f"Quant: {val_quant:.4f}")
            print(f"{msg}\n")
            _file_logger.info(msg)
        else:
            msg = (f"[Epoch {epoch}] Val Loss: {val_loss:.4f} | "
                   f"Rec: {val_rec:.4f} | "
                   f"Perc: {val_perc:.4f} | "
                   f"Quant: {val_quant:.4f}")
            print(f"{msg}\n")
            _file_logger.info(msg)

    def on_validation_end(self) -> None:
        """Restore training weights after EMA validation."""
        if self.ema_decay > 0 and self._ema_backup:
            self._restore_from_ema()
            _file_logger.info(
                f'[Step {self.global_step}] Restored training weights after EMA validation'
            )
    
    def configure_optimizers(self):
        # ── Separate generator and discriminator parameters ──────────
        gen_params = []
        disc_params = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if 'gan_crit' in name:
                disc_params.append(param)
            else:
                gen_params.append(param)
        
        gen_opt = self.optimizer(gen_params)
        
        # ── GAN 비활성화 시 disc optimizer를 생성하지 않음 ────────────
        # gan_loss_weight > 0 으로 변경하면 자동으로 disc_opt가 복원됨
        # ── Warmup + CosineAnnealing 복합 스케줄러 ───────────────────
        # warmup: 0 → warmup_steps 선형 증가 (0 → base_lr)
        # cosine: warmup_steps → max_steps 코사인 감소 (base_lr → eta_min)
        max_steps = getattr(self.trainer, 'max_steps', 300000) or 300000
        eta_min = 1e-5
        base_lr = gen_opt.param_groups[0]['lr']
        eta_min_ratio = eta_min / base_lr  # LambdaLR은 배율을 반환

        def warmup_cosine_lambda(current_step: int) -> float:
            if current_step < self.warmup_steps:
                # 완전한 0에서 시작하면 초반에 optimizer 상태가 불안정해질 수 있어 1e-8 floor 사용
                return max(1e-8, float(current_step) / float(max(1, self.warmup_steps)))
            progress = (current_step - self.warmup_steps) / max(1, max_steps - self.warmup_steps)
            cosine_val = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
            return max(eta_min_ratio, cosine_val)

        if self.gan_loss_weight > 0 and len(disc_params) > 0:
            disc_opt = AdamW(disc_params, lr=self.disc_lr, betas=(0.9, 0.9), weight_decay=1e-4)
            _file_logger.info(
                f'Optimizers: gen_params={sum(p.numel() for p in gen_params):,}, '
                f'disc_params={sum(p.numel() for p in disc_params):,}, '
                f'disc_lr={self.disc_lr}, disc_steps={self.disc_steps}, '
                f'gan_warmup_steps={self.gan_warmup_steps}, '
                f'scheduler=warmup({self.warmup_steps})+cosine(max={max_steps}, eta_min={eta_min})'
            )
            gen_sched = torch.optim.lr_scheduler.LambdaLR(gen_opt, lr_lambda=warmup_cosine_lambda)
            return [gen_opt, disc_opt], [gen_sched]
        else:
            # GAN disabled: single-optimizer AE training
            _file_logger.info(
                f'Optimizers (GAN OFF): gen_params={sum(p.numel() for p in gen_params):,}, '
                f'disc_params={sum(p.numel() for p in disc_params):,} (unused), '
                f'scheduler=warmup({self.warmup_steps})+cosine(max={max_steps}, eta_min={eta_min})'
            )
            gen_sched = torch.optim.lr_scheduler.LambdaLR(gen_opt, lr_lambda=warmup_cosine_lambda)
            return [gen_opt], [gen_sched]