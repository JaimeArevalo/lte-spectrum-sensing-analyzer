"""
Modelos de redes neuronales para spectrum sensing.
Autor: Proyecto Spectrum Sensing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SpectrumSensingCNN(nn.Module):
    """
    Red Neuronal Convolucional para clasificación binaria de spectrum sensing.
    Arquitectura optimizada para espectrogramas de señales I/Q.
    """
    
    def __init__(self, 
                 input_channels: int = 1,
                 input_height: int = 64,
                 input_width: int = 64,
                 num_classes: int = 2,
                 dropout_rate: float = 0.5):
        """
        Inicializa la CNN para spectrum sensing.
        
        Args:
            input_channels (int): Número de canales de entrada (1 para grayscale)
            input_height (int): Altura del espectrograma de entrada
            input_width (int): Ancho del espectrograma de entrada
            num_classes (int): Número de clases (2 para binario: ocupado/libre)
            dropout_rate (float): Tasa de dropout para regularización
        """
        super(SpectrumSensingCNN, self).__init__()
        
        self.input_channels = input_channels
        self.input_height = input_height
        self.input_width = input_width
        self.num_classes = num_classes
        self.dropout_rate = dropout_rate
        
        # Primera capa convolucional
        self.conv1 = nn.Conv2d(
            in_channels=input_channels,
            out_channels=32,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Segunda capa convolucional
        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Tercera capa convolucional
        self.conv3 = nn.Conv2d(
            in_channels=64,
            out_channels=128,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Cuarta capa convolucional
        self.conv4 = nn.Conv2d(
            in_channels=128,
            out_channels=256,
            kernel_size=3,
            stride=1,
            padding=1
        )
        self.bn4 = nn.BatchNorm2d(256)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Calcular el tamaño después de las convoluciones
        self.feature_size = self._calculate_conv_output_size()
        
        # Capas completamente conectadas
        self.dropout = nn.Dropout(dropout_rate)
        self.fc1 = nn.Linear(self.feature_size, 512)
        self.fc2 = nn.Linear(512, 128)
        self.fc3 = nn.Linear(128, num_classes)
        
        # Inicialización de pesos
        self._initialize_weights()
        
    def _calculate_conv_output_size(self) -> int:
        """
        Calcula el tamaño de salida después de todas las capas convolucionales.
        
        Returns:
            int: Tamaño de la característica aplanada
        """
        # Simular el paso hacia adelante para obtener el tamaño
        with torch.no_grad():
            x = torch.zeros(1, self.input_channels, self.input_height, self.input_width)
            x = self.pool1(F.relu(self.bn1(self.conv1(x))))
            x = self.pool2(F.relu(self.bn2(self.conv2(x))))
            x = self.pool3(F.relu(self.bn3(self.conv3(x))))
            x = self.pool4(F.relu(self.bn4(self.conv4(x))))
            return x.numel()
    
    def _initialize_weights(self):
        """
        Inicializa los pesos de la red usando inicialización Xavier/He.
        """
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                nn.init.constant_(module.bias, 0)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Paso hacia adelante de la red.
        
        Args:
            x (torch.Tensor): Tensor de entrada con forma (batch_size, channels, height, width)
            
        Returns:
            torch.Tensor: Logits de salida con forma (batch_size, num_classes)
        """
        # Bloque convolucional 1
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.pool1(x)
        
        # Bloque convolucional 2
        x = self.conv2(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.pool2(x)
        
        # Bloque convolucional 3
        x = self.conv3(x)
        x = self.bn3(x)
        x = F.relu(x)
        x = self.pool3(x)
        
        # Bloque convolucional 4
        x = self.conv4(x)
        x = self.bn4(x)
        x = F.relu(x)
        x = self.pool4(x)
        
        # Aplanar para capas FC
        x = x.view(x.size(0), -1)
        
        # Capas completamente conectadas
        x = self.dropout(x)
        x = self.fc1(x)
        x = F.relu(x)
        
        x = self.dropout(x)
        x = self.fc2(x)
        x = F.relu(x)
        
        x = self.fc3(x)
        
        return x
    
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """
        Obtiene las probabilidades de clasificación.
        
        Args:
            x (torch.Tensor): Tensor de entrada
            
        Returns:
            torch.Tensor: Probabilidades de cada clase
        """
        logits = self.forward(x)
        return F.softmax(logits, dim=1)
    
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """
        Realiza predicciones de clase.
        
        Args:
            x (torch.Tensor): Tensor de entrada
            
        Returns:
            torch.Tensor: Predicciones de clase
        """
        with torch.no_grad():
            logits = self.forward(x)
            return torch.argmax(logits, dim=1)


class SimpleSpectrumCNN(nn.Module):
    """
    Versión simplificada de CNN para spectrum sensing.
    Útil para datasets pequeños o como baseline.
    """
    
    def __init__(self, 
                 input_channels: int = 1,
                 input_height: int = 64,
                 input_width: int = 64,
                 num_classes: int = 2):
        """
        Inicializa la CNN simple.
        
        Args:
            input_channels (int): Número de canales de entrada
            input_height (int): Altura del espectrograma
            input_width (int): Ancho del espectrograma
            num_classes (int): Número de clases
        """
        super(SimpleSpectrumCNN, self).__init__()
        
        self.conv1 = nn.Conv2d(input_channels, 16, kernel_size=5, padding=2)
        self.pool1 = nn.MaxPool2d(2, 2)
        
        self.conv2 = nn.Conv2d(16, 32, kernel_size=5, padding=2)
        self.pool2 = nn.MaxPool2d(2, 2)
        
        # Calcular tamaño después de pooling
        conv_output_size = (input_height // 4) * (input_width // 4) * 32
        
        self.fc1 = nn.Linear(conv_output_size, 64)
        self.fc2 = nn.Linear(64, num_classes)
        self.dropout = nn.Dropout(0.3)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Paso hacia adelante de la red simple."""
        x = self.pool1(F.relu(self.conv1(x)))
        x = self.pool2(F.relu(self.conv2(x)))
        
        x = x.view(x.size(0), -1)
        
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        
        return x


class MultiClassSpectrumCNN(nn.Module):
    """
    CNN extendida para clasificación multiclase de tipos de señal.
    Permite clasificar entre diferentes tipos de modulación/señales.
    """
    
    def __init__(self, 
                 input_channels: int = 1,
                 input_height: int = 64,
                 input_width: int = 64,
                 num_classes: int = 8,  # Por ejemplo: ruido, AM, FM, BPSK, QPSK, LTE, 5G
                 dropout_rate: float = 0.5):
        """
        Inicializa la CNN multiclase.
        
        Args:
            input_channels (int): Número de canales de entrada
            input_height (int): Altura del espectrograma
            input_width (int): Ancho del espectrograma
            num_classes (int): Número total de clases de señales
            dropout_rate (float): Tasa de dropout
        """
        super(MultiClassSpectrumCNN, self).__init__()
        
        # Arquitectura más profunda para multiclase
        self.features = nn.Sequential(
            # Bloque 1
            nn.Conv2d(input_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Bloque 2
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Bloque 3
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            
            # Bloque 4
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        
        # Calcular tamaño de características
        self.feature_size = self._get_conv_output_size(input_height, input_width)
        
        # Clasificador
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(self.feature_size, 1024),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(1024, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_classes)
        )
        
    def _get_conv_output_size(self, height: int, width: int) -> int:
        """Calcula el tamaño de salida de las capas convolucionales."""
        # Después de 4 MaxPool2d con stride=2: dimensiones se dividen por 16
        out_height = height // 16
        out_width = width // 16
        return 512 * out_height * out_width
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Paso hacia adelante."""
        x = self.features(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x


def create_model(model_type: str = "standard", 
                input_shape: Tuple[int, int, int] = (1, 64, 64),
                num_classes: int = 2,
                **kwargs) -> nn.Module:
    """
    Factory function para crear diferentes tipos de modelos.
    
    Args:
        model_type (str): Tipo de modelo ("standard", "simple", "multiclass")
        input_shape (Tuple[int, int, int]): Forma de entrada (channels, height, width)
        num_classes (int): Número de clases
        **kwargs: Argumentos adicionales para el modelo
        
    Returns:
        nn.Module: Modelo creado
    """
    channels, height, width = input_shape
    
    if model_type == "standard":
        return SpectrumSensingCNN(
            input_channels=channels,
            input_height=height,
            input_width=width,
            num_classes=num_classes,
            **kwargs
        )
    elif model_type == "simple":
        return SimpleSpectrumCNN(
            input_channels=channels,
            input_height=height,
            input_width=width,
            num_classes=num_classes
        )
    elif model_type == "multiclass":
        return MultiClassSpectrumCNN(
            input_channels=channels,
            input_height=height,
            input_width=width,
            num_classes=num_classes,
            **kwargs
        )
    else:
        raise ValueError(f"Tipo de modelo no reconocido: {model_type}")


def count_parameters(model: nn.Module) -> int:
    """
    Cuenta el número total de parámetros entrenables en el modelo.
    
    Args:
        model (nn.Module): Modelo de PyTorch
        
    Returns:
        int: Número de parámetros entrenables
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def model_summary(model: nn.Module, input_shape: Tuple[int, int, int, int]) -> None:
    """
    Imprime un resumen del modelo.
    
    Args:
        model (nn.Module): Modelo de PyTorch
        input_shape (Tuple[int, int, int, int]): Forma de entrada (batch, channels, height, width)
    """
    print(f"Resumen del modelo:")
    print(f"Arquitectura: {model.__class__.__name__}")
    print(f"Parámetros entrenables: {count_parameters(model):,}")
    
    # Calcular tamaño en memoria aproximado
    param_size = sum(p.nelement() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.nelement() * b.element_size() for b in model.buffers())
    total_size = param_size + buffer_size
    
    print(f"Tamaño del modelo: {total_size / 1024**2:.2f} MB")
    
    # Probar con entrada dummy
    try:
        with torch.no_grad():
            dummy_input = torch.randn(*input_shape)
            output = model(dummy_input)
            print(f"Forma de entrada: {tuple(dummy_input.shape)}")
            print(f"Forma de salida: {tuple(output.shape)}")
    except Exception as e:
        print(f"Error al probar el modelo: {str(e)}")


if __name__ == "__main__":
    # Ejemplo de uso y pruebas
    logger.info("Probando modelos de spectrum sensing...")
    
    # Definir forma de entrada
    batch_size = 8
    channels = 1
    height = 64
    width = 64
    input_shape = (batch_size, channels, height, width)
    
    # Probar modelo estándar
    print("\n" + "="*50)
    print("MODELO ESTÁNDAR")
    print("="*50)
    model_standard = create_model("standard", (channels, height, width), num_classes=2)
    model_summary(model_standard, input_shape)
    
    # Probar modelo simple
    print("\n" + "="*50)
    print("MODELO SIMPLE")
    print("="*50)
    model_simple = create_model("simple", (channels, height, width), num_classes=2)
    model_summary(model_simple, input_shape)
    
    # Probar modelo multiclase
    print("\n" + "="*50)
    print("MODELO MULTICLASE")
    print("="*50)
    model_multiclass = create_model("multiclass", (channels, height, width), num_classes=8)
    model_summary(model_multiclass, input_shape)
    
    # Probar predicción
    print("\n" + "="*50)
    print("PRUEBA DE PREDICCIÓN")
    print("="*50)
    dummy_data = torch.randn(input_shape)
    
    with torch.no_grad():
        output = model_standard(dummy_data)
        predictions = model_standard.predict(dummy_data)
        probabilities = model_standard.predict_proba(dummy_data)
        
        print(f"Salida raw (logits): {output.shape}")
        print(f"Predicciones: {predictions}")
        print(f"Probabilidades: {probabilities.shape}")
        print(f"Probabilidades de la primera muestra: {probabilities[0]}")
    
    print("\nTodos los modelos funcionan correctamente!")