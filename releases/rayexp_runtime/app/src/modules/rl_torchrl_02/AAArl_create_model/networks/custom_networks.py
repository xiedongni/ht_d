# /workspace/rl_torchrl/AAArl_create_model/networks/custom_networks.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Any, List, Optional, Tuple, Union, Callable
import math
import numpy as np

from .base_network import BaseNetwork, PolicyNetwork, ValueNetwork, QNetwork
from .mlp import MLPNetwork


class UNetWrapper(BaseNetwork):
    """UNet包装器（用于图像输入的轨道交会任务）"""
    
    def __init__(
        self,
        input_channels: int = 1,
        output_dim: int = 3,  # 轨道交会动作维度
        base_channels: int = 32,
        num_layers: int = 4,
        activation: str = "relu",
        dropout_rate: float = 0.0,
        batch_norm: bool = True,
        initialization: str = "xavier",
        image_size: Tuple[int, int] = (64, 64),
        **kwargs
    ):
        """
        初始化UNet包装器（针对轨道交会任务优化）
        
        Args:
            input_channels: 输入通道数（状态表示为图像）
            output_dim: 输出维度（动作维度）
            base_channels: 基础通道数
            num_layers: UNet深度
            activation: 激活函数
            dropout_rate: dropout率
            batch_norm: 是否使用批归一化
            initialization: 权重初始化方法
            image_size: 输入图像大小
            **kwargs: 额外参数
        """
        super().__init__(
            input_channels=input_channels,
            output_dim=output_dim,
            base_channels=base_channels,
            num_layers=num_layers,
            activation=activation,
            dropout_rate=dropout_rate,
            batch_norm=batch_norm,
            initialization=initialization,
            image_size=image_size,
            **kwargs
        )
        
        self.input_channels = input_channels
        self.output_dim = output_dim
        self.base_channels = base_channels
        self.num_layers = num_layers
        self.image_size = image_size
        
        # 构建UNet
        self.encoder = self._build_encoder()
        self.decoder = self._build_decoder()
        
        # 全局平均池化 + MLP输出层
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        
        # 计算编码器输出通道
        encoder_output_channels = base_channels * (2 ** (num_layers - 1))
        self.output_mlp = nn.Sequential(
            nn.Linear(encoder_output_channels, 256),
            self.get_activation_fn(activation),
            nn.Dropout(dropout_rate),
            nn.Linear(256, 128),
            self.get_activation_fn(activation),
            nn.Linear(128, output_dim)
        )
        
        # 初始化权重
        self.initialize_weights(initialization)
    
    def _build_encoder(self) -> nn.ModuleList:
        """构建编码器"""
        encoder = nn.ModuleList()
        in_channels = self.input_channels
        
        for i in range(self.num_layers):
            out_channels = self.base_channels * (2 ** i)
            encoder.append(
                ConvBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    activation=self.activation,
                    batch_norm=self.batch_norm,
                    dropout_rate=self.dropout_rate
                )
            )
            in_channels = out_channels
        
        return encoder
    
    def _build_decoder(self) -> nn.ModuleList:
        """构建解码器"""
        decoder = nn.ModuleList()
        
        for i in range(self.num_layers - 1, 0, -1):
            in_channels = self.base_channels * (2 ** i)
            out_channels = self.base_channels * (2 ** (i - 1))
            decoder.append(
                UpConvBlock(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    activation=self.activation,
                    batch_norm=self.batch_norm,
                    dropout_rate=self.dropout_rate
                )
            )
        
        return decoder
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, channels, height, width) 或 (batch, features)
            
        Returns:
            输出张量，形状为 (batch, output_dim)
        """
        # 如果输入是特征向量，转换为图像
        if x.dim() == 2:
            x = self._features_to_image(x)
        
        # 编码器
        encoder_outputs = []
        
        for encoder_block in self.encoder:
            x = encoder_block(x)
            encoder_outputs.append(x)
            if x.size(-1) > 2:  # 只在尺寸足够大时下采样
                x = F.max_pool2d(x, kernel_size=2, stride=2)
        
        # 解码器
        for i, decoder_block in enumerate(self.decoder):
            # 上采样
            x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=True)
            
            # 跳跃连接
            skip_idx = self.num_layers - i - 2
            if skip_idx >= 0 and skip_idx < len(encoder_outputs):
                # 调整skip connection的尺寸
                skip = encoder_outputs[skip_idx]
                if skip.shape[2:] != x.shape[2:]:
                    skip = F.interpolate(skip, size=x.shape[2:], mode='bilinear', align_corners=True)
                x = torch.cat([x, skip], dim=1)
            
            x = decoder_block(x)
        
        # 全局池化和MLP
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        x = self.output_mlp(x)
        
        return x
    
    def _features_to_image(self, features: torch.Tensor) -> torch.Tensor:
        """将特征向量转换为图像"""
        batch_size = features.size(0)
        
        # 简单的特征重塑和卷积
        target_pixels = self.image_size[0] * self.image_size[1] * self.input_channels
        
        if features.size(1) < target_pixels:
            # 填充特征
            padding = torch.zeros(batch_size, target_pixels - features.size(1), 
                                 device=features.device)
            features = torch.cat([features, padding], dim=1)
        elif features.size(1) > target_pixels:
            # 截断特征
            features = features[:, :target_pixels]
        
        # 重塑为图像
        x = features.view(batch_size, self.input_channels, 
                         self.image_size[0], self.image_size[1])
        
        return x


class ConvBlock(nn.Module):
    """卷积块"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "relu",
        batch_norm: bool = True,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        self.activation = self._get_activation_fn(activation)
        
        if batch_norm:
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.bn2 = nn.BatchNorm2d(out_channels)
        else:
            self.bn1 = nn.Identity()
            self.bn2 = nn.Identity()
        
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
        
        # 残差连接（如果输入输出通道相同）
        self.use_residual = (in_channels == out_channels)
        if not self.use_residual and in_channels != out_channels:
            self.residual_conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)
    
    def _get_activation_fn(self, activation: str) -> Callable:
        """获取激活函数"""
        activation_fns = {
            "relu": F.relu,
            "leaky_relu": lambda x: F.leaky_relu(x, 0.2),
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
            "gelu": F.gelu,
        }
        return activation_fns.get(activation.lower(), F.relu)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        identity = x
        
        # 第一层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)
        
        # 第二层
        x = self.conv2(x)
        x = self.bn2(x)
        
        # 残差连接
        if self.use_residual:
            x = x + identity
        elif hasattr(self, 'residual_conv'):
            x = x + self.residual_conv(identity)
        
        x = self.activation(x)
        x = self.dropout(x)
        
        return x


class UpConvBlock(nn.Module):
    """上采样卷积块"""
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        activation: str = "relu",
        batch_norm: bool = True,
        dropout_rate: float = 0.0
    ):
        super().__init__()
        
        # 输入通道 * 2 因为包含跳跃连接
        self.conv = nn.Conv2d(in_channels * 2, out_channels, kernel_size=3, padding=1)
        self.conv1 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        
        self.activation = self._get_activation_fn(activation)
        
        if batch_norm:
            self.bn = nn.BatchNorm2d(out_channels)
            self.bn1 = nn.BatchNorm2d(out_channels)
            self.bn2 = nn.BatchNorm2d(out_channels)
        else:
            self.bn = nn.Identity()
            self.bn1 = nn.Identity()
            self.bn2 = nn.Identity()
        
        self.dropout = nn.Dropout2d(dropout_rate) if dropout_rate > 0 else nn.Identity()
    
    def _get_activation_fn(self, activation: str) -> Callable:
        """获取激活函数"""
        activation_fns = {
            "relu": F.relu,
            "leaky_relu": lambda x: F.leaky_relu(x, 0.2),
            "tanh": torch.tanh,
            "sigmoid": torch.sigmoid,
            "gelu": F.gelu,
        }
        return activation_fns.get(activation.lower(), F.relu)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 第一层（处理拼接后的特征）
        x = self.conv(x)
        x = self.bn(x)
        x = self.activation(x)
        
        # 第二层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.activation(x)
        
        # 第三层
        x = self.conv2(x)
        x = self.bn2(x)
        x = self.activation(x)
        
        x = self.dropout(x)
        
        return x


class GANWrapper(BaseNetwork):
    """GAN包装器（可用于轨道交会任务的数据增强或模仿学习）"""
    
    def __init__(
        self,
        state_dim: int = 17,
        action_dim: int = 3,
        latent_dim: int = 64,
        generator_config: Dict[str, Any] = None,
        discriminator_config: Dict[str, Any] = None,
        use_state_condition: bool = True,
        **kwargs
    ):
        """
        初始化GAN包装器（针对轨道交会任务优化）
        
        Args:
            state_dim: 状态维度
            action_dim: 动作维度
            latent_dim: 潜在空间维度
            generator_config: 生成器配置
            discriminator_config: 判别器配置
            use_state_condition: 是否使用状态条件
            **kwargs: 额外参数
        """
        super().__init__(
            state_dim=state_dim,
            action_dim=action_dim,
            latent_dim=latent_dim,
            generator_config=generator_config or {},
            discriminator_config=discriminator_config or {},
            use_state_condition=use_state_condition,
            **kwargs
        )
        
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim
        self.use_state_condition = use_state_condition
        
        # 创建生成器和判别器
        self.generator = self._create_generator()
        self.discriminator = self._create_discriminator()
        
        # 初始化权重
        self.initialize_weights("xavier")
    
    def _create_generator(self) -> nn.Module:
        """创建生成器（生成动作）"""
        config = self.generator_config
        
        if not config:
            # 默认生成器配置
            generator_input_dim = self.latent_dim
            if self.use_state_condition:
                generator_input_dim += self.state_dim
            
            config = {
                "model_type": "mlp",
                "model_params": {
                    "input_size": generator_input_dim,
                    "output_size": self.action_dim,
                    "hidden_sizes": [256, 256, 128],
                    "activation": "leaky_relu",
                    "output_activation": "tanh",  # 动作在[-1, 1]范围
                    "dropout_rate": 0.1,
                    "layer_norm": True
                }
            }
        
        model_type = config.get("model_type", "mlp")
        model_params = config.get("model_params", {})
        
        if model_type == "mlp":
            return MLPNetwork(**model_params)
        else:
            raise ValueError(f"不支持的网络类型: {model_type}")
    
    def _create_discriminator(self) -> nn.Module:
        """创建判别器（判别状态-动作对）"""
        config = self.discriminator_config
        
        if not config:
            # 默认判别器配置
            discriminator_input_dim = self.action_dim
            if self.use_state_condition:
                discriminator_input_dim += self.state_dim
            
            config = {
                "model_type": "mlp",
                "model_params": {
                    "input_size": discriminator_input_dim,
                    "output_size": 1,  # 真实/生成概率
                    "hidden_sizes": [256, 128, 64],
                    "activation": "leaky_relu",
                    "output_activation": "sigmoid",  # 二分类输出
                    "dropout_rate": 0.2,
                    "layer_norm": True
                }
            }
        
        model_type = config.get("model_type", "mlp")
        model_params = config.get("model_params", {})
        
        if model_type == "mlp":
            return MLPNetwork(**model_params)
        else:
            raise ValueError(f"不支持的网络类型: {model_type}")
    
    def generate(self, z: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
        """
        生成动作
        
        Args:
            z: 噪声向量，形状为 (batch, latent_dim)
            state: 状态条件，形状为 (batch, state_dim)
            
        Returns:
            生成的动作，形状为 (batch, action_dim)
        """
        if self.use_state_condition and state is not None:
            # 拼接噪声和状态
            generator_input = torch.cat([z, state], dim=-1)
        else:
            generator_input = z
        
        return self.generator(generator_input)
    
    def discriminate(self, x: torch.Tensor, state: torch.Tensor = None) -> torch.Tensor:
        """
        判别样本
        
        Args:
            x: 动作，形状为 (batch, action_dim)
            state: 状态条件，形状为 (batch, state_dim)
            
        Returns:
            判别结果，形状为 (batch, 1)
        """
        if self.use_state_condition and state is not None:
            # 拼接动作和状态
            discriminator_input = torch.cat([x, state], dim=-1)
        else:
            discriminator_input = x
        
        return self.discriminator(discriminator_input)
    
    def forward(self, z: torch.Tensor, state: torch.Tensor = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            z: 噪声向量
            state: 状态条件
            
        Returns:
            generated_action: 生成的动作
            discrimination: 判别结果
        """
        generated_action = self.generate(z, state)
        discrimination = self.discriminate(generated_action, state)
        
        return generated_action, discrimination


class TransformerNetwork(BaseNetwork):
    """Transformer网络（用于处理序列化的轨道交会状态）"""
    
    def __init__(
        self,
        input_dim: int = 17,
        output_dim: int = 3,
        d_model: int = 128,
        nhead: int = 8,
        num_layers: int = 4,
        dim_feedforward: int = 512,
        dropout: float = 0.1,
        activation: str = "relu",
        max_seq_length: int = 50,  # 轨道交会最大步数
        use_positional_encoding: bool = True,
        **kwargs
    ):
        """
        初始化Transformer网络（针对轨道交会任务优化）
        
        Args:
            input_dim: 输入维度（状态维度）
            output_dim: 输出维度（动作维度）
            d_model: 模型维度
            nhead: 注意力头数
            num_layers: Transformer层数
            dim_feedforward: 前馈网络维度
            dropout: dropout率
            activation: 激活函数
            max_seq_length: 最大序列长度
            use_positional_encoding: 是否使用位置编码
            **kwargs: 额外参数
        """
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            max_seq_length=max_seq_length,
            use_positional_encoding=use_positional_encoding,
            **kwargs
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.d_model = d_model
        self.max_seq_length = max_seq_length
        self.use_positional_encoding = use_positional_encoding
        
        # 输入投影层
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # 位置编码
        if use_positional_encoding:
            self.positional_encoding = PositionalEncoding(d_model, max_seq_length, dropout)
        else:
            self.positional_encoding = None
        
        # Transformer编码器层
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers
        )
        
        # 输出层
        self.output_projection = nn.Linear(d_model, output_dim)
        
        # 初始化权重
        self.initialize_weights("xavier")
    
    def forward(self, x: torch.Tensor, mask: torch.Tensor = None) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 (batch, seq_len, input_dim) 或 (batch, input_dim)
            mask: 注意力掩码，形状为 (batch, seq_len)
            
        Returns:
            输出张量，形状为 (batch, output_dim) 或 (batch, seq_len, output_dim)
        """
        batch_size = x.size(0)
        
        # 处理单步输入
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
            return_single = True
        else:
            return_single = False
        
        seq_len = x.size(1)
        
        # 输入投影
        x = self.input_projection(x) * math.sqrt(self.d_model)
        
        # 位置编码
        if self.positional_encoding is not None:
            x = self.positional_encoding(x)
        
        # Transformer编码器
        x = self.transformer_encoder(x, src_key_padding_mask=mask)
        
        # 输出投影
        x = self.output_projection(x)
        
        # 对于轨道交会任务，通常取最后一个时间步的输出
        if return_single or self.output_dim != x.size(-1):
            # 如果是单步输入或需要聚合，取最后一个时间步
            x = x[:, -1, :]
        
        return x


class PositionalEncoding(nn.Module):
    """位置编码（针对轨道交会任务优化）"""
    
    def __init__(self, d_model: int, max_len: int = 100, dropout: float = 0.1):
        super().__init__()
        
        self.dropout = nn.Dropout(p=dropout)
        
        # 创建位置编码矩阵
        position = torch.arange(max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # 注册为缓冲区
        self.register_buffer('pe', pe.unsqueeze(0))  # (1, max_len, d_model)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        x = x + self.pe[:, :x.size(1)]
        return self.dropout(x)


class EnsembleNetwork(BaseNetwork):
    """集成网络（多个网络的集合，提高稳定性）"""
    
    def __init__(
        self,
        network_configs: List[Dict[str, Any]],
        aggregation: str = "mean",  # 'mean', 'max', 'min', 'median', 'vote'
        output_dim: int = None,
        **kwargs
    ):
        """
        初始化集成网络
        
        Args:
            network_configs: 网络配置列表
            aggregation: 聚合方法
            output_dim: 输出维度（如果为None则从第一个网络获取）
            **kwargs: 额外参数
        """
        super().__init__(
            network_configs=network_configs,
            aggregation=aggregation,
            output_dim=output_dim,
            **kwargs
        )
        
        self.network_configs = network_configs
        self.aggregation = aggregation
        self.num_networks = len(network_configs)
        
        # 创建网络集合
        self.networks = nn.ModuleList()
        for config in network_configs:
            network = self._create_network_from_config(config)
            self.networks.append(network)
        
        # 设置输入输出维度
        if self.networks:
            first_network = self.networks[0]
            self.input_dim = getattr(first_network, 'input_dim', None)
            if output_dim is None:
                self.output_dim = getattr(first_network, 'output_dim', None)
            else:
                self.output_dim = output_dim
    
    def _create_network_from_config(self, config: Dict[str, Any]) -> nn.Module:
        """从配置创建网络"""
        model_type = config.get("model_type", "mlp")
        model_params = config.get("model_params", {})
        
        if model_type == "mlp":
            return MLPNetwork(**model_params)
        elif model_type == "transformer":
            return TransformerNetwork(**model_params)
        elif model_type == "unet":
            return UNetWrapper(**model_params)
        else:
            raise ValueError(f"不支持的网络类型: {model_type}")
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            聚合后的输出
        """
        if self.num_networks == 0:
            raise ValueError("集成网络中没有网络")
        
        # 收集所有网络的输出
        outputs = []
        for network in self.networks:
            output = network(x)
            outputs.append(output)
        
        # 堆叠输出
        stacked = torch.stack(outputs, dim=0)  # (num_networks, batch, output_dim)
        
        # 聚合
        if self.aggregation == "mean":
            result = torch.mean(stacked, dim=0)
        elif self.aggregation == "max":
            result = torch.max(stacked, dim=0)[0]
        elif self.aggregation == "min":
            result = torch.min(stacked, dim=0)[0]
        elif self.aggregation == "median":
            result = torch.median(stacked, dim=0)[0]
        elif self.aggregation == "vote":
            # 对于分类任务
            if stacked.dim() == 3 and stacked.size(-1) > 1:
                # 多分类：投票
                votes = torch.argmax(stacked, dim=-1)  # (num_networks, batch)
                result = torch.mode(votes, dim=0)[0]  # (batch,)
                result = F.one_hot(result, num_classes=stacked.size(-1)).float()
            else:
                # 回归任务：使用平均
                result = torch.mean(stacked, dim=0)
        else:
            raise ValueError(f"不支持的聚合方法: {self.aggregation}")
        
        return result
    
    def forward_individual(self, x: torch.Tensor, network_idx: int) -> torch.Tensor:
        """前向传播单个网络"""
        if network_idx < 0 or network_idx >= self.num_networks:
            raise IndexError(f"网络索引超出范围: {network_idx}")
        
        return self.networks[network_idx](x)
    
    def get_network_outputs(self, x: torch.Tensor) -> List[torch.Tensor]:
        """获取所有网络的输出"""
        outputs = []
        for network in self.networks:
            outputs.append(network(x))
        return outputs


class MultiHeadNetwork(BaseNetwork):
    """多头网络（共享特征提取，多个输出头）"""
    
    def __init__(
        self,
        input_dim: int,
        output_configs: List[Dict[str, Any]],
        shared_hidden_sizes: List[int] = [256, 256],
        shared_activation: str = "relu",
        shared_dropout_rate: float = 0.1,
        use_shared_batch_norm: bool = False,
        initialization: str = "xavier",
        **kwargs
    ):
        """
        初始化多头网络
        
        Args:
            input_dim: 输入维度
            output_configs: 输出头配置列表
            shared_hidden_sizes: 共享隐藏层大小
            shared_activation: 共享层激活函数
            shared_dropout_rate: 共享层dropout率
            use_shared_batch_norm: 共享层是否使用批归一化
            initialization: 权重初始化方法
            **kwargs: 额外参数
        """
        super().__init__(
            input_dim=input_dim,
            output_configs=output_configs,
            shared_hidden_sizes=shared_hidden_sizes,
            shared_activation=shared_activation,
            shared_dropout_rate=shared_dropout_rate,
            use_shared_batch_norm=use_shared_batch_norm,
            initialization=initialization,
            **kwargs
        )
        
        self.input_dim = input_dim
        self.output_configs = output_configs
        self.num_heads = len(output_configs)
        
        # 构建共享特征提取器
        self.shared_features = self._build_shared_features(shared_hidden_sizes)
        
        # 构建输出头
        self.heads = nn.ModuleList()
        for config in output_configs:
            head = self._build_head(config)
            self.heads.append(head)
        
        # 初始化权重
        self.initialize_weights(initialization)
    
    def _build_shared_features(self, hidden_sizes: List[int]) -> nn.Sequential:
        """构建共享特征提取器"""
        layers = []
        prev_size = self.input_dim
        
        for size in hidden_sizes:
            layers.append(nn.Linear(prev_size, size))
            
            if self.use_shared_batch_norm:
                layers.append(nn.BatchNorm1d(size))
            
            layers.append(self.get_activation_fn(self.shared_activation))
            
            if self.shared_dropout_rate > 0:
                layers.append(nn.Dropout(self.shared_dropout_rate))
            
            prev_size = size
        
        return nn.Sequential(*layers)
    
    def _build_head(self, config: Dict[str, Any]) -> nn.Module:
        """构建单个输出头"""
        head_type = config.get("type", "mlp")
        output_dim = config.get("output_dim", 1)
        hidden_sizes = config.get("hidden_sizes", [128, 64])
        activation = config.get("activation", "relu")
        dropout_rate = config.get("dropout_rate", 0.1)
        output_activation = config.get("output_activation", None)
        
        if head_type == "mlp":
            # 输入维度是共享特征的输出维度
            input_dim = self.shared_hidden_sizes[-1] if self.shared_hidden_sizes else self.input_dim
            
            return MLPNetwork(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_sizes=hidden_sizes,
                activation=activation,
                output_activation=output_activation,
                dropout_rate=dropout_rate
            )
        elif head_type == "gaussian":
            # 高斯输出头（用于连续动作）
            from .mlp import GaussianMLPPolicy
            
            input_dim = self.shared_hidden_sizes[-1] if self.shared_hidden_sizes else self.input_dim
            
            return GaussianMLPPolicy(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_sizes=hidden_sizes,
                activation=activation,
                dropout_rate=dropout_rate
            )
        else:
            raise ValueError(f"不支持的输出头类型: {head_type}")
    
    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 输入张量
            
        Returns:
            所有输出头的输出列表
        """
        # 共享特征提取
        features = self.shared_features(x)
        
        # 各输出头的输出
        outputs = []
        for head in self.heads:
            output = head(features)
            outputs.append(output)
        
        return outputs
    
    def forward_head(self, x: torch.Tensor, head_idx: int) -> torch.Tensor:
        """前向传播单个输出头"""
        if head_idx < 0 or head_idx >= self.num_heads:
            raise IndexError(f"输出头索引超出范围: {head_idx}")
        
        features = self.shared_features(x)
        return self.heads[head_idx](features)


class AttentionMLP(BaseNetwork):
    """带注意力机制的MLP（用于处理状态中的不同部分）"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        hidden_sizes: List[int] = [256, 256],
        attention_heads: int = 4,
        attention_dim: int = 64,
        activation: str = "relu",
        dropout_rate: float = 0.1,
        use_layer_norm: bool = True,
        use_residual: bool = True,
        **kwargs
    ):
        """
        初始化AttentionMLP
        
        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            hidden_sizes: 隐藏层大小
            attention_heads: 注意力头数
            attention_dim: 注意力维度
            activation: 激活函数
            dropout_rate: dropout率
            use_layer_norm: 是否使用层归一化
            use_residual: 是否使用残差连接
            **kwargs: 额外参数
        """
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            hidden_sizes=hidden_sizes,
            attention_heads=attention_heads,
            attention_dim=attention_dim,
            activation=activation,
            dropout_rate=dropout_rate,
            use_layer_norm=use_layer_norm,
            use_residual=use_residual,
            **kwargs
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.attention_heads = attention_heads
        self.use_layer_norm = use_layer_norm
        self.use_residual = use_residual
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, attention_dim * attention_heads)
        
        # 自注意力层
        self.attention = nn.MultiheadAttention(
            embed_dim=attention_dim * attention_heads,
            num_heads=attention_heads,
            dropout=dropout_rate,
            batch_first=True
        )
        
        # 层归一化
        if use_layer_norm:
            self.norm1 = nn.LayerNorm(attention_dim * attention_heads)
            self.norm2 = nn.LayerNorm(attention_dim * attention_heads)
        else:
            self.norm1 = nn.Identity()
            self.norm2 = nn.Identity()
        
        # 前馈网络
        self.feedforward = self._build_feedforward(attention_dim * attention_heads, hidden_sizes)
        
        # 输出投影
        self.output_projection = nn.Linear(hidden_sizes[-1] if hidden_sizes else attention_dim * attention_heads, 
                                          output_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # 初始化权重
        self.initialize_weights("xavier")
    
    def _build_feedforward(self, input_dim: int, hidden_sizes: List[int]) -> nn.Sequential:
        """构建前馈网络"""
        layers = []
        prev_size = input_dim
        
        for size in hidden_sizes:
            layers.append(nn.Linear(prev_size, size))
            layers.append(self.get_activation_fn(self.activation))
            layers.append(nn.Dropout(self.dropout_rate))
            prev_size = size
        
        return nn.Sequential(*layers)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        batch_size = x.size(0)
        
        # 输入投影
        x_proj = self.input_projection(x)
        
        # 添加序列维度用于注意力
        if x_proj.dim() == 2:
            x_proj = x_proj.unsqueeze(1)  # (batch, 1, features)
        
        # 自注意力
        attn_output, _ = self.attention(x_proj, x_proj, x_proj)
        
        # 残差连接和层归一化
        if self.use_residual:
            x_attn = x_proj + self.dropout(attn_output)
        else:
            x_attn = attn_output
        
        x_attn = self.norm1(x_attn)
        
        # 前馈网络
        ff_output = self.feedforward(x_attn)
        
        # 残差连接和层归一化
        if self.use_residual:
            x_out = x_attn + self.dropout(ff_output)
        else:
            x_out = ff_output
        
        x_out = self.norm2(x_out)
        
        # 输出投影
        if x_out.dim() == 3 and x_out.size(1) == 1:
            x_out = x_out.squeeze(1)
        
        output = self.output_projection(x_out)
        
        return output


class ResidualMLP(BaseNetwork):
    """残差MLP网络（深度网络优化）"""
    
    def __init__(
        self,
        input_dim: int,
        output_dim: int,
        block_sizes: List[int] = [256, 256, 256, 256],  # 每个残差块的输出维度
        num_blocks_per_size: int = 2,  # 每个维度的残差块数量
        activation: str = "relu",
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        use_layer_norm: bool = False,
        initialization: str = "he",
        **kwargs
    ):
        """
        初始化残差MLP
        
        Args:
            input_dim: 输入维度
            output_dim: 输出维度
            block_sizes: 残差块维度列表
            num_blocks_per_size: 每个维度的残差块数量
            activation: 激活函数
            dropout_rate: dropout率
            use_batch_norm: 是否使用批归一化
            use_layer_norm: 是否使用层归一化
            initialization: 权重初始化方法
            **kwargs: 额外参数
        """
        super().__init__(
            input_dim=input_dim,
            output_dim=output_dim,
            block_sizes=block_sizes,
            num_blocks_per_size=num_blocks_per_size,
            activation=activation,
            dropout_rate=dropout_rate,
            use_batch_norm=use_batch_norm,
            use_layer_norm=use_layer_norm,
            initialization=initialization,
            **kwargs
        )
        
        self.input_dim = input_dim
        self.output_dim = output_dim
        
        # 输入投影
        self.input_projection = nn.Linear(input_dim, block_sizes[0])
        
        # 构建残差块
        self.residual_blocks = nn.ModuleList()
        
        # 第一组残差块
        prev_size = block_sizes[0]
        for i in range(num_blocks_per_size):
            block = ResidualBlockMLP(
                hidden_size=prev_size,
                activation=activation,
                dropout_rate=dropout_rate,
                use_batch_norm=use_batch_norm,
                use_layer_norm=use_layer_norm
            )
            self.residual_blocks.append(block)
        
        # 后续组的残差块（包含下采样）
        for i in range(1, len(block_sizes)):
            # 下采样层
            downsample = nn.Linear(prev_size, block_sizes[i])
            self.residual_blocks.append(downsample)
            prev_size = block_sizes[i]
            
            # 当前组的残差块
            for j in range(num_blocks_per_size):
                block = ResidualBlockMLP(
                    hidden_size=prev_size,
                    activation=activation,
                    dropout_rate=dropout_rate,
                    use_batch_norm=use_batch_norm,
                    use_layer_norm=use_layer_norm
                )
                self.residual_blocks.append(block)
        
        # 输出层
        self.output_layer = nn.Linear(prev_size, output_dim)
        
        # 初始化权重
        self.initialize_weights(initialization)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        # 输入投影
        x = self.input_projection(x)
        
        # 残差块
        for block in self.residual_blocks:
            x = block(x)
        
        # 输出层
        x = self.output_layer(x)
        
        return x


class ResidualBlockMLP(nn.Module):
    """残差MLP块"""
    
    def __init__(
        self,
        hidden_size: int,
        activation: str = "relu",
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        use_layer_norm: bool = False
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        
        # 第一个线性层
        self.linear1 = nn.Linear(hidden_size, hidden_size)
        
        # 归一化层
        if use_batch_norm:
            self.norm1 = nn.BatchNorm1d(hidden_size)
        elif use_layer_norm:
            self.norm1 = nn.LayerNorm(hidden_size)
        else:
            self.norm1 = nn.Identity()
        
        # 激活函数
        self.activation = self._get_activation_fn(activation)
        
        # Dropout
        self.dropout = nn.Dropout(dropout_rate)
        
        # 第二个线性层
        self.linear2 = nn.Linear(hidden_size, hidden_size)
        
        # 第二个归一化层
        if use_batch_norm:
            self.norm2 = nn.BatchNorm1d(hidden_size)
        elif use_layer_norm:
            self.norm2 = nn.LayerNorm(hidden_size)
        else:
            self.norm2 = nn.Identity()
    
    def _get_activation_fn(self, activation: str) -> Callable:
        """获取激活函数"""
        activation_fns = {
            "relu": F.relu,
            "leaky_relu": lambda x: F.leaky_relu(x, 0.2),
            "tanh": torch.tanh,
            "gelu": F.gelu,
            "silu": F.silu,
        }
        return activation_fns.get(activation.lower(), F.relu)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        identity = x
        
        # 第一个块
        out = self.linear1(x)
        out = self.norm1(out)
        out = self.activation(out)
        out = self.dropout(out)
        
        # 第二个块
        out = self.linear2(out)
        out = self.norm2(out)
        
        # 残差连接
        out = out + identity
        out = self.activation(out)
        out = self.dropout(out)
        
        return out


# 导出所有类
__all__ = [
    'UNetWrapper',
    'ConvBlock',
    'UpConvBlock',
    'GANWrapper',
    'TransformerNetwork',
    'PositionalEncoding',
    'EnsembleNetwork',
    'MultiHeadNetwork',
    'AttentionMLP',
    'ResidualMLP',
    'ResidualBlockMLP'
]