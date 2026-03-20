"""
Módulo de preprocesamiento para conversion de señales I/Q a espectrogramas.
Autor: Proyecto Spectrum Sensing
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import signal
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class SpectrumPreprocessor:
    """
    Clase para preprocesar señales I/Q y convertirlas a espectrogramas.
    """
    
    def __init__(self, 
                 nperseg: int = 64,
                 noverlap: int = 32,
                 nfft: int = 64,
                 window: str = 'hann'):
        """
        Inicializa el preprocesador.
        
        Args:
            nperseg (int): Longitud de cada segmento para STFT
            noverlap (int): Número de puntos de solapamiento entre segmentos
            nfft (int): Longitud de la FFT
            window (str): Tipo de ventana para STFT
        """
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.nfft = nfft
        self.window = window
        self.scaler = StandardScaler()
        
    def iq_to_spectrogram(self, iq_data: np.ndarray) -> np.ndarray:
        """
        Convierte señales I/Q a espectrogramas usando STFT.
        
        Args:
            iq_data (np.ndarray): Datos I/Q (complejos)
            
        Returns:
            np.ndarray: Espectrogramas en escala logarítmica
        """
        spectrograms = []
        
        for i, iq_sample in enumerate(iq_data):
            if i % 1000 == 0:
                logger.info(f"Procesando muestra {i}/{len(iq_data)}")
            
            # Calcular STFT
            f, t, Zxx = signal.stft(iq_sample, 
                                  nperseg=self.nperseg,
                                  noverlap=self.noverlap,
                                  nfft=self.nfft,
                                  window=self.window)
            
            # Convertir a magnitud y escala logarítmica
            magnitude = np.abs(Zxx)
            
            # Evitar log(0) añadiendo un pequeño epsilon
            epsilon = 1e-10
            log_magnitude = np.log10(magnitude + epsilon)
            
            spectrograms.append(log_magnitude)
        
        return np.array(spectrograms)
    
    def normalize_spectrograms(self, spectrograms: np.ndarray, 
                             fit_scaler: bool = True) -> np.ndarray:
        """
        Normaliza los espectrogramas.
        
        Args:
            spectrograms (np.ndarray): Espectrogramas a normalizar
            fit_scaler (bool): Si ajustar el scaler (True para train, False para test)
            
        Returns:
            np.ndarray: Espectrogramas normalizados
        """
        original_shape = spectrograms.shape
        
        # Reshape para normalización
        spectrograms_flat = spectrograms.reshape(len(spectrograms), -1)
        
        if fit_scaler:
            normalized = self.scaler.fit_transform(spectrograms_flat)
        else:
            normalized = self.scaler.transform(spectrograms_flat)
        
        # Volver a la forma original
        return normalized.reshape(original_shape)
    
    def prepare_data_for_cnn(self, spectrograms: np.ndarray) -> np.ndarray:
        """
        Prepara los espectrogramas para entrada a CNN añadiendo dimensión de canal.
        
        Args:
            spectrograms (np.ndarray): Espectrogramas normalizados
            
        Returns:
            np.ndarray: Datos listos para CNN (N, C, H, W) para PyTorch
        """
        # Añadir dimensión de canal (grayscale)
        if len(spectrograms.shape) == 3:
            spectrograms = np.expand_dims(spectrograms, axis=1)
        
        return spectrograms.astype(np.float32)
    
    def split_dataset(self, X: np.ndarray, y: np.ndarray, 
                     test_size: float = 0.2, 
                     val_size: float = 0.2,
                     random_state: int = 42) -> Tuple[np.ndarray, ...]:
        """
        Divide el dataset en conjuntos de entrenamiento, validación y prueba.
        
        Args:
            X (np.ndarray): Datos de entrada
            y (np.ndarray): Etiquetas
            test_size (float): Proporción del conjunto de prueba
            val_size (float): Proporción del conjunto de validación
            random_state (int): Semilla para reproducibilidad
            
        Returns:
            Tuple: X_train, X_val, X_test, y_train, y_val, y_test
        """
        # Primero dividir en train+val y test
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        # Luego dividir train+val en train y val
        val_size_adjusted = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=random_state, stratify=y_temp
        )
        
        logger.info(f"División del dataset:")
        logger.info(f"  Entrenamiento: {len(X_train)} muestras")
        logger.info(f"  Validación: {len(X_val)} muestras") 
        logger.info(f"  Prueba: {len(X_test)} muestras")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def visualize_spectrogram(self, spectrogram: np.ndarray, 
                            label: int,
                            save_path: Optional[str] = None) -> None:
        """
        Visualiza un espectrograma.
        
        Args:
            spectrogram (np.ndarray): Espectrograma a visualizar
            label (int): Etiqueta de la muestra
            save_path (Optional[str]): Ruta para guardar la imagen
        """
        plt.figure(figsize=(10, 6))
        
        if len(spectrogram.shape) == 3:  # Remover dimensión de canal si existe
            spectrogram = spectrogram.squeeze()
        
        plt.imshow(spectrogram, aspect='auto', origin='lower', cmap='viridis')
        plt.colorbar(label='Magnitud (dB)')
        plt.xlabel('Tiempo')
        plt.ylabel('Frecuencia')
        plt.title(f'Espectrograma - {"Ocupado" if label == 1 else "Libre"}')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        else:
            plt.show()
        
        plt.close()
    
    def process_dataset(self, iq_data: np.ndarray, labels: np.ndarray,
                       test_size: float = 0.2, val_size: float = 0.2,
                       random_state: int = 42) -> Tuple[np.ndarray, ...]:
        """
        Procesa completamente el dataset desde señales I/Q hasta datos listos para CNN.
        
        Args:
            iq_data (np.ndarray): Señales I/Q
            labels (np.ndarray): Etiquetas binarias
            test_size (float): Proporción del conjunto de prueba
            val_size (float): Proporción del conjunto de validación
            random_state (int): Semilla para reproducibilidad
            
        Returns:
            Tuple: Conjuntos de entrenamiento, validación y prueba procesados
        """
        logger.info("Iniciando procesamiento completo del dataset...")
        
        # 1. Convertir I/Q a espectrogramas
        logger.info("Convirtiendo señales I/Q a espectrogramas...")
        spectrograms = self.iq_to_spectrogram(iq_data)
        
        # 2. Dividir el dataset
        logger.info("Dividiendo el dataset...")
        X_train, X_val, X_test, y_train, y_val, y_test = self.split_dataset(
            spectrograms, labels, test_size, val_size, random_state
        )
        
        # 3. Normalizar espectrogramas
        logger.info("Normalizando espectrogramas...")
        X_train_norm = self.normalize_spectrograms(X_train, fit_scaler=True)
        X_val_norm = self.normalize_spectrograms(X_val, fit_scaler=False)
        X_test_norm = self.normalize_spectrograms(X_test, fit_scaler=False)
        
        # 4. Preparar para CNN
        logger.info("Preparando datos para CNN...")
        X_train_cnn = self.prepare_data_for_cnn(X_train_norm)
        X_val_cnn = self.prepare_data_for_cnn(X_val_norm)
        X_test_cnn = self.prepare_data_for_cnn(X_test_norm)
        
        logger.info("Procesamiento completado!")
        logger.info(f"Forma final de los datos:")
        logger.info(f"  X_train: {X_train_cnn.shape}")
        logger.info(f"  X_val: {X_val_cnn.shape}")
        logger.info(f"  X_test: {X_test_cnn.shape}")
        
        return X_train_cnn, X_val_cnn, X_test_cnn, y_train, y_val, y_test


def create_sample_visualizations(preprocessor: SpectrumPreprocessor,
                               spectrograms: np.ndarray, 
                               labels: np.ndarray,
                               save_dir: str = "../outputs/plots/") -> None:
    """
    Crea visualizaciones de muestra de los espectrogramas.
    
    Args:
        preprocessor (SpectrumPreprocessor): Instancia del preprocesador
        spectrograms (np.ndarray): Espectrogramas
        labels (np.ndarray): Etiquetas
        save_dir (str): Directorio para guardar las visualizaciones
    """
    import os
    os.makedirs(save_dir, exist_ok=True)
    
    # Visualizar una muestra ocupada y una libre
    occupied_idx = np.where(labels == 1)[0][0]
    free_idx = np.where(labels == 0)[0][0]
    
    preprocessor.visualize_spectrogram(
        spectrograms[occupied_idx], 
        labels[occupied_idx],
        f"{save_dir}/sample_occupied_spectrogram.png"
    )
    
    preprocessor.visualize_spectrogram(
        spectrograms[free_idx], 
        labels[free_idx],
        f"{save_dir}/sample_free_spectrogram.png"
    )
    
    logger.info(f"Visualizaciones guardadas en {save_dir}")


if __name__ == "__main__":
    # Ejemplo de uso con datos sintéticos
    logger.info("Ejecutando ejemplo de preprocesamiento...")
    
    # Crear datos I/Q sintéticos para prueba
    n_samples = 100
    signal_length = 256
    
    # Generar señales I/Q sintéticas
    iq_synthetic = []
    labels_synthetic = []
    
    for i in range(n_samples):
        if i < n_samples // 2:
            # Señal ocupada: sinusoide + ruido
            t = np.linspace(0, 1, signal_length)
            signal_part = np.exp(1j * 2 * np.pi * 10 * t)  # 10 Hz
            noise = 0.1 * (np.random.randn(signal_length) + 1j * np.random.randn(signal_length))
            iq_sample = signal_part + noise
            labels_synthetic.append(1)
        else:
            # Señal libre: solo ruido
            noise = 0.1 * (np.random.randn(signal_length) + 1j * np.random.randn(signal_length))
            iq_sample = noise
            labels_synthetic.append(0)
        
        iq_synthetic.append(iq_sample)
    
    iq_data = np.array(iq_synthetic)
    labels = np.array(labels_synthetic)
    
    # Procesar con el preprocesador
    preprocessor = SpectrumPreprocessor()
    results = preprocessor.process_dataset(iq_data, labels)
    
    print("Ejemplo de preprocesamiento completado exitosamente!")