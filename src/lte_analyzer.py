"""
Módulo para análisis específico de LTE 5.9 GHz por canales y Resource Blocks.
Autor: Proyecto Spectrum Sensing
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import logging
from scipy import signal
import json
import os
from datetime import datetime
from scipy.interpolate import RegularGridInterpolator
import torch

logger = logging.getLogger(__name__)

# Configuración LTE del dataset
LTE_CONFIG = {
    'center_freq': 5.9e9,      # 5.9 GHz
    'bandwidth': 10e6,         # 10 MHz
    'start_freq': 5.895e9,     # 5.895 GHz
    'end_freq': 5.905e9,       # 5.905 GHz
    'num_rbs': 50,             # 50 Resource Blocks para 10 MHz
    'rb_bandwidth': 180e3,     # 180 kHz por RB (12 subportadoras × 15 kHz)
    'subcarrier_spacing': 15e3, # 15 kHz espaciado entre subportadoras
    'symbols_per_slot': 7,     # 7 símbolos OFDM por slot
    'slots_per_subframe': 2,   # 2 slots por subframe (0.5 ms)
    'subframes_per_frame': 10  # 10 subframes por frame (10 ms)
}

# Definición de canales LTE basados en grupos de Resource Blocks
LTE_CHANNELS = {
    1: {'rbs': list(range(0, 10)), 'name': 'Canal LTE 1', 'freq_range': (5.895e9, 5.8978e9)},
    2: {'rbs': list(range(10, 20)), 'name': 'Canal LTE 2', 'freq_range': (5.8978e9, 5.9006e9)},
    3: {'rbs': list(range(20, 30)), 'name': 'Canal LTE 3', 'freq_range': (5.9006e9, 5.9034e9)},
    4: {'rbs': list(range(30, 40)), 'name': 'Canal LTE 4', 'freq_range': (5.9034e9, 5.9062e9)},
    5: {'rbs': list(range(40, 50)), 'name': 'Canal LTE 5', 'freq_range': (5.9062e9, 5.909e9)}
}


class LTEChannelAnalyzer:
    """
    Analizador específico para canales LTE basado en Resource Blocks.
    """
    
    def __init__(self, 
                 sample_rate: float = 1e6,  # 1 MHz por defecto
                 nperseg: int = 64,
                 noverlap: int = 32,
                 nfft: int = 64,
                 model=None,
                 preprocessor=None):
        """
        Inicializa el analizador LTE.
        
        Args:
            sample_rate (float): Tasa de muestreo en Hz
            nperseg (int): Longitud de segmento para STFT
            noverlap (int): Solapamiento entre segmentos
            nfft (int): Longitud de FFT
            model: Modelo entrenado para clasificación
            preprocessor: Preprocesador de espectrogramas
        """
        self.sample_rate = sample_rate
        self.nperseg = nperseg
        self.noverlap = noverlap
        self.nfft = nfft
        self.model = model
        self.preprocessor = preprocessor
        
        # Configuración LTE del dataset
        self.center_freq = 5.9e9  # 5.9 GHz
        self.bandwidth = 10e6     # 10 MHz
        self.start_freq = self.center_freq - self.bandwidth/2  # 5.895 GHz
        self.end_freq = self.center_freq + self.bandwidth/2    # 5.905 GHz
        
        # LTE 10 MHz = 50 Resource Blocks (RBs)
        # Cada RB = 180 kHz (12 subportadoras × 15 kHz)
        self.num_rbs = 50
        self.rb_bandwidth = 180e3  # 180 kHz por RB
        
        # Agrupar RBs en canales más grandes para análisis
        self.analysis_channels = {
            1: {'rbs': list(range(0, 10)), 'name': 'Canal LTE 1'},
            2: {'rbs': list(range(10, 20)), 'name': 'Canal LTE 2'},
            3: {'rbs': list(range(20, 30)), 'name': 'Canal LTE 3'},
            4: {'rbs': list(range(30, 40)), 'name': 'Canal LTE 4'},
            5: {'rbs': list(range(40, 50)), 'name': 'Canal LTE 5'}
        }
        
        # Calcular frecuencias correspondientes a cada bin de FFT
        self.freq_bins = np.fft.fftfreq(nfft, 1/sample_rate)
        
        logger.info(f"LTE Channel Analyzer inicializado")
        logger.info(f"  Sample rate: {sample_rate/1e6:.1f} MHz")
        logger.info(f"  FFT bins: {nfft}")
        logger.info(f"  Centro de frecuencia: {self.center_freq/1e9:.1f} GHz")
        logger.info(f"  Ancho de banda: {self.bandwidth/1e6:.1f} MHz")
        logger.info(f"  Resource Blocks: {self.num_rbs}")
    
    def get_rb_frequency_range(self, rb_index: int) -> Tuple[float, float]:
        """
        Obtiene el rango de frecuencias para un Resource Block específico.
        
        Args:
            rb_index (int): Índice del Resource Block (0-49)
            
        Returns:
            Tuple[float, float]: (freq_min, freq_max) en Hz
        """
        if rb_index < 0 or rb_index >= self.num_rbs:
            raise ValueError(f"RB {rb_index} no válido. RBs disponibles: 0-{self.num_rbs-1}")
        
        rb_start_freq = self.start_freq + rb_index * self.rb_bandwidth
        rb_end_freq = rb_start_freq + self.rb_bandwidth
        
        return rb_start_freq, rb_end_freq
    
    def get_channel_frequency_range(self, channel: int) -> Tuple[float, float]:
        """
        Obtiene el rango de frecuencias para un canal LTE específico.
        
        Args:
            channel (int): Número de canal (1-5)
            
        Returns:
            Tuple[float, float]: (freq_min, freq_max) en Hz
        """
        if channel not in LTE_CHANNELS:
            raise ValueError(f"Canal {channel} no válido. Canales disponibles: {list(LTE_CHANNELS.keys())}")
        
        return LTE_CHANNELS[channel]['freq_range']
    
    def get_channel_bin_indices(self, channel: int) -> Tuple[int, int]:
        """
        Obtiene los índices de bins de FFT correspondientes a un canal LTE.
        
        Args:
            channel (int): Número de canal
            
        Returns:
            Tuple[int, int]: (start_bin, end_bin)
        """
        freq_min, freq_max = self.get_channel_frequency_range(channel)
        
        # Convertir frecuencias a índices de bins
        start_bin = np.argmin(np.abs(self.freq_bins - freq_min))
        end_bin = np.argmin(np.abs(self.freq_bins - freq_max))
        
        return start_bin, end_bin
    
    def segment_spectrogram_by_channels(self, spectrogram: np.ndarray) -> Dict[int, np.ndarray]:
        """
        Segmenta un espectrograma en los 5 canales LTE.
        
        Args:
            spectrogram (np.ndarray): Espectrograma completo (freq_bins, time_bins)
            
        Returns:
            Dict[int, np.ndarray]: Diccionario con espectrogramas por canal
        """
        channel_spectrograms = {}
        
        for channel in LTE_CHANNELS.keys():
            start_bin, end_bin = self.get_channel_bin_indices(channel)
            
            # Extraer región del canal
            channel_spec = spectrogram[start_bin:end_bin+1, :]
            
            # Redimensionar a tamaño estándar si es necesario
            if channel_spec.shape[0] < 8:  # Mínimo 8 bins de frecuencia
                # Interpolar para llegar al tamaño mínimo
                y_old = np.linspace(0, 1, channel_spec.shape[0])
                x_old = np.linspace(0, 1, channel_spec.shape[1])
                y_new = np.linspace(0, 1, 8)
                x_new = np.linspace(0, 1, channel_spec.shape[1])
                
                # Crear interpolador
                interpolator = RegularGridInterpolator((y_old, x_old), channel_spec, method='linear', bounds_error=False, fill_value=0)
                
                # Crear malla de puntos para interpolación
                Y, X = np.meshgrid(y_new, x_new, indexing='ij')
                points = np.column_stack((Y.ravel(), X.ravel()))
                
                # Asegurar que los puntos estén dentro de los límites
                points[:, 0] = np.clip(points[:, 0], 0, 1)
                points[:, 1] = np.clip(points[:, 1], 0, 1)
                
                # Interpolar
                channel_spec = interpolator(points).reshape(8, channel_spec.shape[1])
            
            channel_spectrograms[channel] = channel_spec
        
        return channel_spectrograms
    
    def analyze_iq_signal(self, iq_signal: np.ndarray) -> Dict[int, Dict]:
        """
        Analiza una señal I/Q y determina el estado de cada canal LTE.
        
        Args:
            iq_signal (np.ndarray): Señal I/Q compleja
            
        Returns:
            Dict[int, Dict]: Resultados por canal
        """
        # Calcular STFT
        f, t, Zxx = signal.stft(iq_signal, 
                               nperseg=self.nperseg,
                               noverlap=self.noverlap,
                               nfft=self.nfft,
                               window='hann')
        
        # Convertir a magnitud y escala logarítmica
        magnitude = np.abs(Zxx)
        epsilon = 1e-10
        log_magnitude = np.log10(magnitude + epsilon)
        
        # Segmentar por canales
        channel_spectrograms = self.segment_spectrogram_by_channels(log_magnitude)
        
        # Analizar cada canal independientemente
        results = {}
        for channel, spec in channel_spectrograms.items():
            channel_result = self._analyze_channel_independently(channel, spec)
            results[channel] = channel_result
        
        return results
    
    def _analyze_channel_independently(self, channel: int, 
                                     spectrogram: np.ndarray) -> Dict:
        """
        Analiza un canal específico de forma independiente.
        
        Args:
            channel (int): Número de canal
            spectrogram (np.ndarray): Espectrograma del canal
            
        Returns:
            Dict: Resultados del análisis del canal
        """
        # Calcular energía del canal
        channel_energy = np.mean(np.abs(spectrogram)**2)
        
        # Detectar actividad basada en energía
        energy_threshold = np.percentile(np.abs(spectrogram).flatten(), 75)
        is_occupied = channel_energy > energy_threshold
        
        # Calcular confianza basada en la energía relativa
        max_energy = np.max(np.abs(spectrogram))
        confidence = min(channel_energy / max_energy if max_energy > 0 else 0, 1.0)
        
        # Obtener información del canal
        freq_min, freq_max = self.get_channel_frequency_range(channel)
        rb_list = LTE_CHANNELS[channel]['rbs']
        
        # Usar modelo si está disponible
        if self.model is not None:
            model_result = self._predict_with_model(spectrogram)
            is_occupied = model_result['is_occupied']
            confidence = model_result['confidence']
        
        return {
            'status': 'OCUPADO' if is_occupied else 'LIBRE',
            'confidence': confidence,
            'energy_level': channel_energy,
            'frequency_range': f'{freq_min/1e6:.1f}-{freq_max/1e6:.1f} MHz',
            'rbs': rb_list,
            'name': LTE_CHANNELS[channel]['name'],
            'rb_count': len(rb_list),
            'bandwidth_mhz': (freq_max - freq_min) / 1e6
        }
    
    def _predict_with_model(self, spectrogram: np.ndarray) -> Dict:
        """
        Realiza predicción usando el modelo entrenado.
        
        Args:
            spectrogram (np.ndarray): Espectrograma del canal
            
        Returns:
            Dict: Resultados de la predicción
        """
        if self.model is None:
            return {'is_occupied': False, 'confidence': 0.0}
        
        try:
            # Preparar entrada para el modelo
            model_input = self._prepare_for_model(spectrogram)
            
            # Realizar predicción
            with torch.no_grad():
                prediction = self.model(model_input)
                probs = torch.softmax(prediction, dim=1)
                confidence = float(torch.max(probs))
                is_occupied = int(torch.argmax(prediction)) == 1
            
            return {
                'is_occupied': is_occupied,
                'confidence': confidence
            }
        except Exception as e:
            logger.warning(f"Error en predicción del modelo: {e}")
            return {'is_occupied': False, 'confidence': 0.0}
    
    def _prepare_for_model(self, spectrogram: np.ndarray) -> torch.Tensor:
        """
        Prepara el espectrograma para el modelo.
        
        Args:
            spectrogram (np.ndarray): Espectrograma del canal
            
        Returns:
            torch.Tensor: Tensor preparado para el modelo
        """
        # Normalizar
        spec_norm = (spectrogram - np.mean(spectrogram)) / (np.std(spectrogram) + 1e-8)
        
        # Convertir a tensor
        spec_tensor = torch.FloatTensor(spec_norm).unsqueeze(0).unsqueeze(0)
        
        return spec_tensor
    
    def generate_lte_report(self, results: Dict[int, Dict]) -> str:
        """
        Genera un reporte detallado del análisis LTE.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis
            
        Returns:
            str: Reporte formateado
        """
        report = []
        report.append("=" * 50)
        report.append("ANÁLISIS SPECTRUM SENSING - LTE 5.9 GHz")
        report.append("=" * 50)
        
        # Contadores
        occupied_channels = 0
        total_rbs = 0
        occupied_rbs = 0
        
        for channel_id in sorted(results.keys()):
            result = results[channel_id]
            
            # Formatear estado con confianza
            status = result['status']
            confidence = result['confidence'] * 100
            freq_range = result['frequency_range']
            rbs = result['rbs']
            
            report.append(f"{result['name']} ({freq_range}): {status:<8} ({confidence:5.1f}%) [RBs {rbs[0]}-{rbs[-1]}]")
            
            # Contar canales ocupados
            if status == 'OCUPADO':
                occupied_channels += 1
                occupied_rbs += len(rbs)
            
            total_rbs += len(rbs)
        
        report.append("")
        
        # Resumen
        total_channels = len(results)
        occupancy_percentage = (occupied_channels / total_channels) * 100
        rb_occupancy_percentage = (occupied_rbs / total_rbs) * 100 if total_rbs > 0 else 0
        
        report.append(f"Resumen LTE: {occupied_channels}/{total_channels} canales ocupados ({occupancy_percentage:.1f}%)")
        report.append(f"Resource Blocks libres: {total_rbs - occupied_rbs}/{total_rbs} ({100-rb_occupancy_percentage:.1f}% de capacidad disponible)")
        
        if occupied_rbs > 0:
            report.append(f"Resource Blocks ocupados: {occupied_rbs} (tráfico detectado)")
        
        # Recomendaciones
        free_channels = [ch for ch, res in results.items() if res['status'] == 'LIBRE']
        if free_channels:
            report.append(f"Canales recomendados para nuevos UEs: {', '.join([f'Canal LTE {ch}' for ch in free_channels])}")
        
        report.append("=" * 50)
        
        return "\n".join(report)
    
    def visualize_lte_status(self, results: Dict[int, Dict], 
                           save_path: Optional[str] = None) -> None:
        """
        Visualiza el estado de los canales LTE.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis
            save_path (Optional[str]): Ruta para guardar la visualización
        """
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
        
        # Gráfico 1: Estado por canal
        channels = list(results.keys())
        statuses = [1 if results[ch]['status'] == 'OCUPADO' else 0 for ch in channels]
        confidences = [results[ch]['confidence'] * 100 for ch in channels]
        
        colors = ['red' if s == 1 else 'green' for s in statuses]
        channel_names = [results[ch]['name'] for ch in channels]
        
        bars = ax1.bar(channel_names, confidences, color=colors, alpha=0.7)
        ax1.set_ylabel('Confianza (%)')
        ax1.set_title('Estado de Canales LTE 5.9 GHz')
        ax1.set_ylim(0, 100)
        
        # Añadir etiquetas de estado
        for bar, status in zip(bars, statuses):
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 1,
                    'OCUPADO' if status else 'LIBRE',
                    ha='center', va='bottom', fontweight='bold')
        
        # Gráfico 2: Distribución de Resource Blocks
        all_rbs = []
        rb_status = []
        
        for channel_id in channels:
            rbs = results[channel_id]['rbs']
            status = results[channel_id]['status']
            
            for rb in rbs:
                all_rbs.append(rb)
                rb_status.append(1 if status == 'OCUPADO' else 0)
        
        colors_rb = ['red' if s == 1 else 'green' for s in rb_status]
        ax2.scatter(all_rbs, [1]*len(all_rbs), c=colors_rb, s=50, alpha=0.7)
        ax2.set_xlabel('Resource Block Index')
        ax2.set_title('Distribución de Resource Blocks LTE')
        ax2.set_ylim(0.5, 1.5)
        ax2.set_yticks([])
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualización LTE guardada en: {save_path}")
        
        plt.show()
    
    def save_lte_analysis(self, results: Dict[int, Dict], 
                         experiment_name: str,
                         results_dir: str = "results/lte_channel_analysis/") -> str:
        """
        Guarda el análisis LTE en archivos.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis
            experiment_name (str): Nombre del experimento
            results_dir (str): Directorio de resultados
            
        Returns:
            str: Ruta del archivo guardado
        """
        os.makedirs(results_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Generar reporte
        report = self.generate_lte_report(results)
        
        # Guardar reporte en texto
        report_path = os.path.join(results_dir, f'{experiment_name}_{timestamp}_lte_report.txt')
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report)
        
        # Guardar resultados en JSON
        def make_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            return obj
        
        json_path = os.path.join(results_dir, f'{experiment_name}_{timestamp}_lte_results.json')
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2, ensure_ascii=False, default=make_serializable)
        
        # Guardar visualización
        plot_path = os.path.join(results_dir, f'{experiment_name}_{timestamp}_lte_visualization.png')
        self.visualize_lte_status(results, save_path=plot_path)
        
        logger.info(f"Análisis LTE guardado:")
        logger.info(f"  Reporte: {report_path}")
        logger.info(f"  JSON: {json_path}")
        logger.info(f"  Visualización: {plot_path}")
        
        return report_path
    
    def analyze_multiple_samples(self, samples: List[np.ndarray]) -> List[Dict[int, Dict]]:
        """
        Analiza múltiples muestras de señales LTE.
        
        Args:
            samples (List[np.ndarray]): Lista de señales I/Q
            
        Returns:
            List[Dict[int, Dict]]: Lista de resultados por muestra
        """
        all_results = []
        
        for i, sample in enumerate(samples):
            logger.info(f"Analizando muestra LTE {i+1}/{len(samples)}")
            results = self.analyze_iq_signal(sample)
            all_results.append(results)
        
        return all_results

    def analyze_lte_channels(self, signal_data):
        """
        Analiza ocupación de canales LTE
        """
        # Usar el método analyze_iq_signal que ya existe y funciona
        return self.analyze_iq_signal(signal_data)
    
    def _prepare_channel_for_model(self, channel_data):
        """
        Prepara los datos del canal para el modelo CNN
        """
        # Redimensionar a tamaño estándar si es necesario
        if channel_data.shape[0] < 8:
            # Interpolar para llegar al tamaño mínimo
            y_old = np.linspace(0, 1, channel_data.shape[0])
            x_old = np.linspace(0, 1, channel_data.shape[1])
            y_new = np.linspace(0, 1, 8)
            x_new = np.linspace(0, 1, channel_data.shape[1])
            
            # Crear interpolador
            interpolator = RegularGridInterpolator((y_old, x_old), channel_data, method='linear', bounds_error=False, fill_value=0)
            
            # Crear malla de puntos para interpolación
            Y, X = np.meshgrid(y_new, x_new, indexing='ij')
            points = np.column_stack((Y.ravel(), X.ravel()))
            
            # Asegurar que los puntos estén dentro de los límites
            points[:, 0] = np.clip(points[:, 0], 0, 1)
            points[:, 1] = np.clip(points[:, 1], 0, 1)
            
            # Interpolar
            channel_data = interpolator(points).reshape(8, channel_data.shape[1])
        
        # Normalizar
        channel_data = (channel_data - np.mean(channel_data)) / (np.std(channel_data) + 1e-8)
        
        # Convertir a tensor
        channel_tensor = torch.FloatTensor(channel_data).unsqueeze(0).unsqueeze(0)  # (1, 1, H, W)
        
        return channel_tensor
    
    def generate_lte_channel_report(self, results: Dict[int, Dict]) -> str:
        """
        Genera un reporte detallado del análisis de canales LTE.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis por canal
            
        Returns:
            str: Reporte formateado
        """
        report = []
        report.append("=" * 60)
        report.append("ANÁLISIS SPECTRUM SENSING - LTE 5.9 GHz")
        report.append("=" * 60)
        report.append("")
        
        # Resumen ejecutivo
        total_channels = len(results)
        occupied_channels = sum(1 for r in results.values() if r['status'] == 'OCUPADO')
        free_channels = sum(1 for r in results.values() if r['status'] == 'LIBRE')
        no_data_channels = sum(1 for r in results.values() if r['status'] == 'NO_DATA')
        
        report.append("RESUMEN EJECUTIVO:")
        report.append(f"  • Total de canales LTE: {total_channels}")
        report.append(f"  • Canales ocupados: {occupied_channels}")
        report.append(f"  • Canales libres: {free_channels}")
        report.append(f"  • Canales sin datos: {no_data_channels}")
        report.append(f"  • Tasa de ocupación: {occupied_channels/total_channels*100:.1f}%")
        report.append("")
        
        # Configuración LTE
        report.append("CONFIGURACIÓN LTE:")
        report.append(f"  • Centro de frecuencia: {self.center_freq/1e9:.1f} GHz")
        report.append(f"  • Ancho de banda total: {self.bandwidth/1e6:.1f} MHz")
        report.append(f"  • Resource Blocks totales: {self.num_rbs}")
        report.append(f"  • Ancho por RB: {self.rb_bandwidth/1e3:.1f} kHz")
        report.append("")
        
        # Detalles por canal
        report.append("DETALLES POR CANAL:")
        report.append("-" * 60)
        
        for channel_id in sorted(results.keys()):
            result = results[channel_id]
            
            if result['status'] == 'NO_DATA':
                report.append(f"Canal LTE {channel_id}: NO DATA")
                continue
            
            status_icon = "🔴" if result['status'] == 'OCUPADO' else "🟢"
            confidence_bar = "█" * int(result['confidence'] * 10) + "░" * (10 - int(result['confidence'] * 10))
            
            report.append(f"{status_icon} Canal LTE {channel_id}: {result['status']}")
            report.append(f"    Frecuencia: {result.get('frequency_range', 'N/A')}")
            report.append(f"    RBs: {result.get('rbs', [])}")
            report.append(f"    Confianza: {result['confidence']:.3f} [{confidence_bar}]")
            report.append(f"    Energía: {result.get('avg_energy', 0):.2e}")
            report.append(f"    Muestras analizadas: {result.get('samples_analyzed', 1)}")
            report.append(f"    Tasa de ocupación: {result.get('occupation_rate', 0):.1%}")
            report.append("")
        
        # Recomendaciones
        report.append("RECOMENDACIONES:")
        if occupied_channels > free_channels:
            report.append("  ⚠️  Alta ocupación detectada - Considerar optimización de recursos")
        else:
            report.append("  ✅ Espectro disponible - Oportunidad para asignación de recursos")
        
        if no_data_channels > 0:
            report.append(f"  ⚠️  {no_data_channels} canales sin datos - Verificar configuración")
        
        report.append("")
        report.append("=" * 60)
        
        return "\n".join(report)
    
    def save_lte_channel_analysis(self, results: Dict[int, Dict], 
                                 experiment_name: str,
                                 results_dir: str = "results/lte_channel_analysis/") -> str:
        """
        Guarda el análisis de canales LTE en formato JSON.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis
            experiment_name (str): Nombre del experimento
            results_dir (str): Directorio de resultados
            
        Returns:
            str: Ruta del archivo guardado
        """
        os.makedirs(results_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Preparar datos para serialización
        def make_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, np.bool_):
                return bool(obj)
            else:
                return obj
        
        # Crear estructura de datos completa
        analysis_data = {
            'experiment_name': experiment_name,
            'timestamp': timestamp,
            'lte_config': {
                'center_freq': self.center_freq,
                'bandwidth': self.bandwidth,
                'start_freq': self.start_freq,
                'end_freq': self.end_freq,
                'num_rbs': self.num_rbs,
                'rb_bandwidth': self.rb_bandwidth
            },
            'analysis_channels': self.analysis_channels,
            'results': results,
            'summary': {
                'total_channels': len(results),
                'occupied_channels': sum(1 for r in results.values() if r['status'] == 'OCUPADO'),
                'free_channels': sum(1 for r in results.values() if r['status'] == 'LIBRE'),
                'no_data_channels': sum(1 for r in results.values() if r['status'] == 'NO_DATA'),
                'occupation_rate': sum(1 for r in results.values() if r['status'] == 'OCUPADO') / len(results)
            }
        }
        
        # Serializar y guardar
        serializable_data = json.loads(json.dumps(analysis_data, default=make_serializable))
        
        filename = f"{experiment_name}_{timestamp}_lte_channel_analysis.json"
        filepath = os.path.join(results_dir, filename)
        
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(serializable_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Análisis LTE guardado: {filepath}")
        return filepath
    
    def visualize_lte_channel_status(self, results: Dict[int, Dict], 
                                    save_path: Optional[str] = None) -> None:
        """
        Visualiza el estado de los canales LTE.
        
        Args:
            results (Dict[int, Dict]): Resultados del análisis
            save_path (Optional[str]): Ruta para guardar la visualización
        """
        # Preparar datos para visualización
        channels = list(results.keys())
        statuses = [results[c]['status'] for c in channels]
        confidences = [results[c]['confidence'] for c in channels]
        energies = [results[c].get('avg_energy', 0) for c in channels]
        
        # Crear figura con subplots
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 12))
        fig.suptitle('Análisis de Canales LTE 5.9 GHz', fontsize=16, fontweight='bold')
        
        # 1. Estado de ocupación por canal
        colors = ['red' if s == 'OCUPADO' else 'green' if s == 'LIBRE' else 'gray' for s in statuses]
        bars1 = ax1.bar(channels, [1 if s != 'NO_DATA' else 0 for s in statuses], color=colors, alpha=0.7)
        ax1.set_title('Estado de Ocupación por Canal')
        ax1.set_xlabel('Canal LTE')
        ax1.set_ylabel('Estado')
        ax1.set_ylim(0, 1.2)
        ax1.set_xticks(channels)
        
        # Añadir etiquetas de estado
        for i, (bar, status) in enumerate(zip(bars1, statuses)):
            if status != 'NO_DATA':
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05, 
                        status, ha='center', va='bottom', fontweight='bold')
        
        # 2. Nivel de confianza por canal
        bars2 = ax2.bar(channels, confidences, color='skyblue', alpha=0.7)
        ax2.set_title('Nivel de Confianza por Canal')
        ax2.set_xlabel('Canal LTE')
        ax2.set_ylabel('Confianza')
        ax2.set_ylim(0, 1)
        ax2.set_xticks(channels)
        
        # Añadir valores de confianza
        for bar, conf in zip(bars2, confidences):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02, 
                    f'{conf:.3f}', ha='center', va='bottom')
        
        # 3. Energía promedio por canal
        bars3 = ax3.bar(channels, energies, color='orange', alpha=0.7)
        ax3.set_title('Energía Promedio por Canal')
        ax3.set_xlabel('Canal LTE')
        ax3.set_ylabel('Energía')
        ax3.set_xticks(channels)
        ax3.ticklabel_format(style='scientific', axis='y', scilimits=(0,0))
        
        # 4. Distribución de Resource Blocks
        rb_counts = [len(results[c].get('rbs', [])) for c in channels]
        bars4 = ax4.bar(channels, rb_counts, color='purple', alpha=0.7)
        ax4.set_title('Resource Blocks por Canal')
        ax4.set_xlabel('Canal LTE')
        ax4.set_ylabel('Número de RBs')
        ax4.set_xticks(channels)
        
        # Añadir valores de RBs
        for bar, rb_count in zip(bars4, rb_counts):
            ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5, 
                    str(rb_count), ha='center', va='bottom')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Visualización LTE guardada: {save_path}")
        
        plt.show()
    
    def analyze_multiple_samples(self, samples: List[np.ndarray]) -> List[Dict[int, Dict]]:
        """
        Analiza múltiples muestras de señales LTE.
        
        Args:
            samples (List[np.ndarray]): Lista de señales I/Q
            
        Returns:
            List[Dict[int, Dict]]: Resultados por muestra
        """
        all_results = []
        
        for i, sample in enumerate(samples):
            logger.info(f"Analizando muestra LTE {i+1}/{len(samples)}")
            results = self.analyze_lte_channels(sample)
            all_results.append(results)
        
        return all_results

    def segment_lte_channels(self, spectrogram, sample_rate):
        """
        Segmenta espectrograma en canales LTE basados en Resource Blocks
        """
        channels_data = {}
        
        # Calcular bins de frecuencia
        freq_bins = np.fft.fftfreq(spectrogram.shape[1], 1/sample_rate)
        
        for channel_id, channel_info in self.analysis_channels.items():
            # Calcular frecuencia de inicio y fin para este grupo de RBs
            start_rb = min(channel_info['rbs'])
            end_rb = max(channel_info['rbs'])
            
            channel_start_freq = self.start_freq + start_rb * self.rb_bandwidth
            channel_end_freq = self.start_freq + (end_rb + 1) * self.rb_bandwidth
            
            # Encontrar índices correspondientes
            channel_indices = np.where(
                (freq_bins >= channel_start_freq) & (freq_bins <= channel_end_freq)
            )[0]
            
            if len(channel_indices) > 0:
                channel_spectrogram = spectrogram[:, channel_indices]
                channels_data[channel_id] = {
                    'data': channel_spectrogram,
                    'start_freq': channel_start_freq,
                    'end_freq': channel_end_freq,
                    'rbs': channel_info['rbs'],
                    'name': channel_info['name']
                }
            else:
                channels_data[channel_id] = None
        
        return channels_data


def create_lte_channel_analyzer(sample_rate: float = 1e6, 
                               model=None, 
                               preprocessor=None) -> LTEChannelAnalyzer:
    """
    Factory function para crear un analizador LTE.
    
    Args:
        sample_rate (float): Tasa de muestreo
        model: Modelo entrenado
        preprocessor: Preprocesador
        
    Returns:
        LTEChannelAnalyzer: Analizador LTE configurado
    """
    return LTEChannelAnalyzer(
        sample_rate=sample_rate,
        model=model,
        preprocessor=preprocessor
    ) 