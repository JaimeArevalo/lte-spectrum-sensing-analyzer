"""
Módulo para cargar y manejar el dataset unificado de spectrum sensing.
Autor: Proyecto Spectrum Sensing
"""

import h5py
import numpy as np
from typing import Tuple, Dict, Any, List
import logging

# Configuración de logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class DatasetLoader:
    """
    Clase para cargar y manejar el dataset unificado de spectrum sensing.
    """
    
    def __init__(self, dataset_path: str):
        """
        Inicializa el cargador de dataset.
        
        Args:
            dataset_path (str): Ruta al archivo dataset_unificado.hdf5
        """
        self.dataset_path = dataset_path
        self.data = None
        self.labels = None
        self.metadata = {}
        
    def load_dataset(self, max_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Carga el dataset unificado desde el archivo HDF5.
        
        Args:
            max_samples (int, optional): Máximo número de muestras a cargar
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Datos de señales I/Q y etiquetas
        """
        try:
            with h5py.File(self.dataset_path, 'r') as f:
                logger.info(f"Cargando dataset desde: {self.dataset_path}")
                
                # Explorar la estructura del archivo
                self._explore_hdf5_structure(f)
                
                # Cargar los datos principales
                # Asumimos que las señales I/Q están en un grupo llamado 'signals' o similar
                # Adaptaremos según la estructura real del archivo
                self.data, self.labels = self._extract_data_and_labels(f, max_samples)
                
                logger.info(f"Dataset cargado exitosamente:")
                logger.info(f"  - Forma de los datos: {self.data.shape}")
                logger.info(f"  - Forma de las etiquetas: {self.labels.shape}")
                logger.info(f"  - Número de muestras ocupadas: {np.sum(self.labels)}")
                logger.info(f"  - Número de muestras libres: {len(self.labels) - np.sum(self.labels)}")
                
                return self.data, self.labels
                
        except Exception as e:
            logger.error(f"Error al cargar el dataset: {str(e)}")
            raise
    
    def _explore_hdf5_structure(self, f: h5py.File) -> None:
        """
        Explora la estructura del archivo HDF5 para entender su organización.
        
        Args:
            f (h5py.File): Archivo HDF5 abierto
        """
        logger.info("Explorando estructura del archivo HDF5...")
        
        # Solo mostrar información de alto nivel
        top_level_keys = list(f.keys())
        logger.info(f"Claves de nivel superior: {top_level_keys}")
        
        # Contar elementos totales sin mostrar detalles
        total_items = 0
        for name, obj in f.items():
            if hasattr(obj, 'shape'):
                total_items += 1
        
        logger.info(f"Total de datasets encontrados: {total_items}")
        
        # Mostrar solo las primeras 3 claves como ejemplo
        if total_items > 0:
            logger.info("Ejemplos de estructura (primeras 3 claves):")
            count = 0
            for name, obj in f.items():
                if count >= 3:
                    break
                if hasattr(obj, 'shape'):
                    logger.info(f"  {name}: {type(obj).__name__}, forma: {obj.shape}, tipo: {obj.dtype}")
                    count += 1
    
    def _extract_data_and_labels(self, f: h5py.File, max_samples: int = None) -> Tuple[np.ndarray, np.ndarray]:
        """
        Extrae los datos y genera las etiquetas del archivo HDF5.
        
        Args:
            f (h5py.File): Archivo HDF5 abierto
            max_samples (int, optional): Máximo número de muestras a cargar
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Datos y etiquetas
        """
        # Buscar los datasets principales
        data = None
        labels = None
        
        # Intentar cargar mat_X y mat_X_label (estructura principal)
        if 'mat_X' in f.keys() and 'mat_X_label' in f.keys():
            logger.info("Cargando datasets principales: mat_X y mat_X_label")
            data = np.array(f['mat_X'])
            labels = np.array(f['mat_X_label']).flatten()  # Aplanar a 1D
            
            logger.info(f"Datos cargados: {data.shape}")
            logger.info(f"Etiquetas cargadas: {labels.shape}")
            
            # Transponer para que cada fila sea una muestra
            if len(data.shape) == 2:
                data = data.T  # Ahora será (92500, 1760)
                logger.info(f"Datos transpuestos: {data.shape}")
            
            # Limitar el número de muestras si se especifica
            if max_samples is not None and max_samples < len(data):
                logger.info(f"Limitando a {max_samples} muestras de {len(data)} disponibles")
                # Tomar muestras aleatorias balanceadas
                occupied_indices = np.where(labels == 1)[0]
                free_indices = np.where(labels == 0)[0]
                
                # Calcular cuántas muestras de cada clase
                samples_per_class = max_samples // 2
                if len(occupied_indices) < samples_per_class or len(free_indices) < samples_per_class:
                    samples_per_class = min(len(occupied_indices), len(free_indices))
                
                # Seleccionar muestras aleatorias
                np.random.seed(42)  # Para reproducibilidad
                selected_occupied = np.random.choice(occupied_indices, samples_per_class, replace=False)
                selected_free = np.random.choice(free_indices, samples_per_class, replace=False)
                selected_indices = np.concatenate([selected_occupied, selected_free])
                np.random.shuffle(selected_indices)  # Mezclar
                
                data = data[selected_indices]
                labels = labels[selected_indices]
                
                logger.info(f"Datos limitados: {data.shape}")
                logger.info(f"Etiquetas limitadas: {labels.shape}")
            
            return data, labels
        
        # Estructura típica esperada para datasets unificados (fallback)
        possible_data_keys = ['signals', 'data', 'iq_data', 'X', 'samples']
        possible_label_keys = ['labels', 'y', 'targets', 'classes']
        
        # Intentar encontrar los datos
        for key in possible_data_keys:
            if key in f.keys():
                data = np.array(f[key])
                logger.info(f"Datos encontrados en clave: {key}")
                break
        
        # Intentar encontrar las etiquetas
        for key in possible_label_keys:
            if key in f.keys():
                labels = np.array(f[key])
                logger.info(f"Etiquetas encontradas en clave: {key}")
                break
        
        # Si no se encuentran etiquetas, generarlas basándose en la energía de la señal
        if data is not None and labels is None:
            logger.info("No se encontraron etiquetas, generándolas basándose en la energía de la señal")
            labels = self._generate_labels_from_energy(data)
        
        # Si no se encuentran datos, usar la primera clave disponible como datos
        if data is None:
            keys = list(f.keys())
            if keys:
                data = np.array(f[keys[0]])
                logger.info(f"Usando datos de la primera clave disponible: {keys[0]}")
                if labels is None:
                    labels = self._generate_labels_from_energy(data)
        
        if data is None:
            raise ValueError("No se pudieron encontrar datos válidos en el archivo HDF5")
        
        # Asegurar que los datos estén en formato complejo si son I/Q
        if data.shape[-1] == 2:  # Datos I/Q separados
            data = data[..., 0] + 1j * data[..., 1]
        
        return data, labels
    
    def _generate_labels_from_energy(self, data: np.ndarray) -> np.ndarray:
        """
        Genera etiquetas binarias basándose en la energía de la señal.
        
        Args:
            data (np.ndarray): Datos de señales I/Q
            
        Returns:
            np.ndarray: Etiquetas binarias (1: ocupado, 0: libre)
        """
        # Calcular la energía de cada muestra
        if np.iscomplexobj(data):
            energy = np.mean(np.abs(data)**2, axis=-1)
        else:
            if len(data.shape) > 1:
                energy = np.mean(data**2, axis=-1)
            else:
                energy = data**2
        
        # Usar un umbral basado en percentiles para clasificar
        threshold = np.percentile(energy, 70)  # 70% como umbral
        labels = (energy > threshold).astype(int)
        
        logger.info(f"Etiquetas generadas con umbral de energía: {threshold}")
        logger.info(f"Porcentaje de muestras ocupadas: {np.mean(labels)*100:.2f}%")
        
        return labels
    
    def get_dataset_info(self) -> Dict[str, Any]:
        """
        Obtiene información sobre el dataset cargado.
        
        Returns:
            Dict[str, Any]: Información del dataset
        """
        if self.data is None or self.labels is None:
            raise ValueError("Dataset no cargado. Ejecute load_dataset() primero.")
        
        return {
            'num_samples': len(self.data),
            'data_shape': self.data.shape,
            'data_type': self.data.dtype,
            'num_occupied': np.sum(self.labels),
            'num_free': len(self.labels) - np.sum(self.labels),
            'occupation_ratio': np.mean(self.labels),
            'is_complex': np.iscomplexobj(self.data)
        }


def load_spectrum_dataset(dataset_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Función de conveniencia para cargar el dataset de spectrum sensing.
    
    Args:
        dataset_path (str): Ruta al archivo dataset_unificado.hdf5
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: Datos de señales I/Q y etiquetas binarias
    """
    loader = DatasetLoader(dataset_path)
    return loader.load_dataset()


# =============================================================================
# FUNCIONALIDAD ESPECÍFICA PARA LTE
# =============================================================================

class LTEDatasetLoader(DatasetLoader):
    """
    Clase especializada para cargar y filtrar señales LTE del dataset.
    """
    
    def __init__(self, dataset_path: str, lte_band_only: bool = True):
        """
        Inicializa el cargador de dataset LTE.
        
        Args:
            dataset_path (str): Ruta al archivo dataset_unificado.hdf5
            lte_band_only (bool): Si True, filtra solo señales LTE
        """
        super().__init__(dataset_path)
        self.lte_band_only = lte_band_only
        
        # Configuración LTE del dataset
        self.lte_config = {
            'center_freq': 5.9e9,      # 5.9 GHz
            'bandwidth': 10e6,         # 10 MHz
            'start_freq': 5.895e9,     # 5.895 GHz
            'end_freq': 5.905e9,       # 5.905 GHz
            'num_rbs': 50,             # 50 Resource Blocks
            'rb_bandwidth': 180e3,     # 180 kHz por RB
            'subcarrier_spacing': 15e3, # 15 kHz
            'expected_mcs_range': (1, 28),  # MCS indices esperados
            'expected_traffic_range': (5e6, 50e6)  # 5-50 Mbps
        }
    
    def load_lte_dataset(self, max_samples: int = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Carga el dataset filtrando señales LTE.
        
        Args:
            max_samples (int, optional): Máximo número de muestras a cargar
            
        Returns:
            Tuple[np.ndarray, np.ndarray, Dict]: Datos, etiquetas y metadatos LTE
        """
        # Cargar dataset completo
        data, labels = self.load_dataset(max_samples)
        
        if self.lte_band_only:
            # Filtrar señales LTE
            data, labels, metadata = self._filter_lte_signals(data, labels)
        else:
            # Usar todas las señales pero identificar las LTE
            metadata = self._extract_lte_metadata(data, labels)
        
        return data, labels, metadata
    
    def _filter_lte_signals(self, data: np.ndarray, labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray, Dict]:
        """
        Filtra señales que presentan características LTE.
        
        Args:
            data (np.ndarray): Datos de señales I/Q
            labels (np.ndarray): Etiquetas
            
        Returns:
            Tuple[np.ndarray, np.ndarray, Dict]: Datos filtrados, etiquetas y metadatos
        """
        logger.info("Filtrando señales LTE del dataset...")
        
        lte_indices = []
        lte_metadata = []
        
        for i, signal in enumerate(data):
            # Analizar características de la señal
            signal_info = self._analyze_lte_characteristics(signal)
            
            if self._is_lte_signal(signal_info):
                lte_indices.append(i)
                lte_metadata.append(signal_info)
        
        logger.info(f"Señales LTE detectadas: {len(lte_indices)} de {len(data)} ({len(lte_indices)/len(data)*100:.1f}%)")
        
        if len(lte_indices) == 0:
            logger.warning("No se detectaron señales LTE. Usando todas las señales.")
            return data, labels, self._extract_lte_metadata(data, labels)
        
        # Filtrar datos y etiquetas
        filtered_data = data[lte_indices]
        filtered_labels = labels[lte_indices]
        
        # Crear metadatos consolidados
        metadata = {
            'lte_signals_count': len(lte_indices),
            'total_signals_count': len(data),
            'lte_percentage': len(lte_indices) / len(data) * 100,
            'lte_config': self.lte_config,
            'signal_characteristics': lte_metadata,
            'filtered_indices': lte_indices
        }
        
        return filtered_data, filtered_labels, metadata
    
    def _analyze_lte_characteristics(self, signal_data: np.ndarray) -> Dict:
        """
        Analiza las características de una señal para determinar si es LTE.
        
        Args:
            signal_data (np.ndarray): Señal I/Q
            
        Returns:
            Dict: Características de la señal
        """
        # Convertir a complejo si es necesario
        if signal_data.dtype != np.complex128 and signal_data.dtype != np.complex64:
            if signal_data.shape[-1] == 2:
                signal_data = signal_data[..., 0] + 1j * signal_data[..., 1]
            else:
                signal_data = signal_data.astype(np.complex64)
        
        # Calcular espectro de potencia
        spectrum = np.abs(np.fft.fft(signal_data))**2
        freq_bins = np.fft.fftfreq(len(signal_data), 1/1e6)  # Asumiendo 1 MHz sample rate
        
        # Características espectrales
        total_energy = np.sum(spectrum)
        peak_freq = freq_bins[np.argmax(spectrum)]
        peak_power = np.max(spectrum)
        
        # Calcular ancho de banda efectivo
        energy_threshold = peak_power * 0.1
        occupied_bins = np.where(spectrum > energy_threshold)[0]
        occupied_bandwidth = len(occupied_bins) / len(spectrum) * 1e6  # MHz
        
        # Detectar estructura OFDMA (múltiples picos)
        peaks, _ = self._find_spectral_peaks(spectrum, min_distance=10)
        num_peaks = len(peaks)
        
        # Calcular uniformidad espectral (característica LTE)
        spectral_uniformity = self._calculate_spectral_uniformity(spectrum)
        
        # Detectar ausencia de portadora central (característica LTE)
        center_bin = len(spectrum) // 2
        center_region = spectrum[center_bin-5:center_bin+6]
        center_power_ratio = np.mean(center_region) / peak_power
        
        return {
            'total_energy': total_energy,
            'peak_frequency_mhz': peak_freq,
            'peak_power': peak_power,
            'occupied_bandwidth_mhz': occupied_bandwidth,
            'num_spectral_peaks': num_peaks,
            'spectral_uniformity': spectral_uniformity,
            'center_power_ratio': center_power_ratio,
            'signal_length': len(signal_data)
        }
    
    def _find_spectral_peaks(self, spectrum: np.ndarray, min_distance: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """
        Encuentra picos espectrales usando scipy.signal.find_peaks.
        
        Args:
            spectrum (np.ndarray): Espectro de potencia
            min_distance (int): Distancia mínima entre picos
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: Posiciones y alturas de los picos
        """
        from scipy.signal import find_peaks
        
        peaks, properties = find_peaks(spectrum, distance=min_distance, prominence=np.max(spectrum)*0.1)
        return peaks, properties
    
    def _calculate_spectral_uniformity(self, spectrum: np.ndarray) -> float:
        """
        Calcula la uniformidad espectral (característica de LTE OFDMA).
        
        Args:
            spectrum (np.ndarray): Espectro de potencia
            
        Returns:
            float: Medida de uniformidad (0-1, donde 1 es muy uniforme)
        """
        # Normalizar espectro
        norm_spectrum = spectrum / np.max(spectrum)
        
        # Calcular desviación estándar (menor = más uniforme)
        std_dev = np.std(norm_spectrum)
        
        # Convertir a uniformidad (0-1)
        uniformity = 1 / (1 + std_dev)
        
        return uniformity
    
    def _is_lte_signal(self, signal_info: Dict) -> bool:
        """
        Determina si una señal presenta características LTE.
        
        Args:
            signal_info (Dict): Características de la señal
            
        Returns:
            bool: True si es probablemente LTE
        """
        # Criterios para identificar LTE:
        
        # 1. Ancho de banda efectivo cercano a 10 MHz
        bandwidth = signal_info['occupied_bandwidth_mhz']
        bandwidth_match = 5 <= bandwidth <= 15  # Rango flexible
        
        # 2. Múltiples picos espectrales (estructura OFDMA)
        num_peaks = signal_info['num_spectral_peaks']
        peaks_match = num_peaks >= 3  # LTE tiene múltiples subportadoras
        
        # 3. Alta uniformidad espectral (característica OFDMA)
        uniformity = signal_info['spectral_uniformity']
        uniformity_match = uniformity > 0.3  # LTE es relativamente uniforme
        
        # 4. Ausencia de portadora central prominente
        center_ratio = signal_info['center_power_ratio']
        center_match = center_ratio < 0.8  # LTE no tiene portadora central fuerte
        
        # 5. Energía total razonable
        energy = signal_info['total_energy']
        energy_match = energy > 1e6  # Señal con energía significativa
        
        # Combinar criterios
        lte_score = sum([bandwidth_match, peaks_match, uniformity_match, center_match, energy_match])
        is_lte = lte_score >= 3  # Al menos 3 de 5 criterios
        
        return is_lte
    
    def _extract_lte_metadata(self, data: np.ndarray, labels: np.ndarray) -> Dict:
        """
        Extrae metadatos específicos de LTE del dataset.
        
        Args:
            data (np.ndarray): Datos de señales
            labels (np.ndarray): Etiquetas
            
        Returns:
            Dict: Metadatos LTE
        """
        logger.info("Extrayendo metadatos LTE...")
        
        # Analizar características de todas las señales
        all_characteristics = []
        lte_signals = []
        
        for i, signal in enumerate(data):
            characteristics = self._analyze_lte_characteristics(signal)
            all_characteristics.append(characteristics)
            
            if self._is_lte_signal(characteristics):
                lte_signals.append({
                    'index': i,
                    'label': labels[i],
                    'characteristics': characteristics
                })
        
        # Estadísticas agregadas
        if lte_signals:
            bandwidths = [s['characteristics']['occupied_bandwidth_mhz'] for s in lte_signals]
            uniformities = [s['characteristics']['spectral_uniformity'] for s in lte_signals]
            peak_counts = [s['characteristics']['num_spectral_peaks'] for s in lte_signals]
            
            metadata = {
                'lte_signals_count': len(lte_signals),
                'total_signals_count': len(data),
                'lte_percentage': len(lte_signals) / len(data) * 100,
                'lte_config': self.lte_config,
                'lte_statistics': {
                    'avg_bandwidth_mhz': np.mean(bandwidths),
                    'std_bandwidth_mhz': np.std(bandwidths),
                    'avg_uniformity': np.mean(uniformities),
                    'avg_peak_count': np.mean(peak_counts),
                    'bandwidth_range': (min(bandwidths), max(bandwidths))
                },
                'lte_signals': lte_signals,
                'all_characteristics': all_characteristics
            }
        else:
            metadata = {
                'lte_signals_count': 0,
                'total_signals_count': len(data),
                'lte_percentage': 0,
                'lte_config': self.lte_config,
                'lte_statistics': {},
                'lte_signals': [],
                'all_characteristics': all_characteristics
            }
        
        return metadata
    
    def identify_lte_signals(self, data: np.ndarray, metadata: Dict = None) -> List[int]:
        """
        Identifica índices de señales LTE en el dataset.
        
        Args:
            data (np.ndarray): Datos de señales
            metadata (Dict, optional): Metadatos existentes
            
        Returns:
            List[int]: Índices de señales LTE
        """
        lte_indices = []
        
        for i, signal in enumerate(data):
            characteristics = self._analyze_lte_characteristics(signal)
            
            if self._is_lte_signal(characteristics):
                lte_indices.append(i)
        
        return lte_indices
    
    def get_lte_channel_info(self) -> Dict:
        """
        Obtiene información sobre los canales LTE configurados.
        
        Returns:
            Dict: Información de canales LTE
        """
        channels = {}
        
        for i in range(1, 6):  # 5 canales LTE
            start_rb = (i - 1) * 10
            end_rb = i * 10 - 1
            
            start_freq = self.lte_config['start_freq'] + start_rb * self.lte_config['rb_bandwidth']
            end_freq = self.lte_config['start_freq'] + (end_rb + 1) * self.lte_config['rb_bandwidth']
            
            channels[i] = {
                'name': f'Canal LTE {i}',
                'rbs': list(range(start_rb, end_rb + 1)),
                'frequency_range_hz': (start_freq, end_freq),
                'frequency_range_mhz': (start_freq/1e6, end_freq/1e6),
                'bandwidth_mhz': (end_freq - start_freq) / 1e6
            }
        
        return {
            'lte_config': self.lte_config,
            'channels': channels,
            'total_channels': 5,
            'total_rbs': 50
        }


def load_lte_dataset(dataset_path: str, lte_band_only: bool = True, 
                    max_samples: int = None) -> Tuple[np.ndarray, np.ndarray, Dict]:
    """
    Función de conveniencia para cargar dataset LTE.
    
    Args:
        dataset_path (str): Ruta al archivo dataset
        lte_band_only (bool): Si True, filtra solo señales LTE
        max_samples (int, optional): Máximo número de muestras
        
    Returns:
        Tuple[np.ndarray, np.ndarray, Dict]: Datos, etiquetas y metadatos LTE
    """
    loader = LTEDatasetLoader(dataset_path, lte_band_only)
    return loader.load_lte_dataset(max_samples)


if __name__ == "__main__":
    # Ejemplo de uso
    dataset_path = "../data/dataset_unificado.hdf5"
    
    try:
        loader = DatasetLoader(dataset_path)
        data, labels = loader.load_dataset()
        info = loader.get_dataset_info()
        
        print("\nInformación del dataset:")
        for key, value in info.items():
            print(f"  {key}: {value}")
            
    except Exception as e:
        print(f"Error: {str(e)}")
        print("Asegúrese de que el archivo dataset_unificado.hdf5 exista en la carpeta data/")