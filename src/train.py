"""
Módulo de entrenamiento para modelos de spectrum sensing.
Autor: Proyecto Spectrum Sensing
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import os
from typing import Dict, List, Tuple, Optional
import logging
import json
from datetime import datetime

logger = logging.getLogger(__name__)


class SpectrumSensingTrainer:
    """
    Clase para entrenar modelos de spectrum sensing.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 device: str = None,
                 model_save_dir: str = "../outputs/models/",
                 plot_save_dir: str = "../outputs/plots/"):
        """
        Inicializa el entrenador.
        
        Args:
            model (nn.Module): Modelo a entrenar
            device (str): Dispositivo de cómputo ('cpu' o 'cuda')
            model_save_dir (str): Directorio para guardar modelos
            plot_save_dir (str): Directorio para guardar gráficos
        """
        self.model = model
        self.device = device if device else ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)
        
        self.model_save_dir = model_save_dir
        self.plot_save_dir = plot_save_dir
        
        # Crear directorios si no existen
        os.makedirs(model_save_dir, exist_ok=True)
        os.makedirs(plot_save_dir, exist_ok=True)
        
        # Métricas de entrenamiento
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
        # Configuración de entrenamiento
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = None
        self.scheduler = None
        
        logger.info(f"Entrenador inicializado en dispositivo: {self.device}")
    
    def setup_training(self, 
                      learning_rate: float = 0.001,
                      weight_decay: float = 1e-4,
                      optimizer_type: str = 'adam',
                      scheduler_type: Optional[str] = 'step',
                      scheduler_params: Optional[Dict] = None):
        """
        Configura el optimizador y scheduler para el entrenamiento.
        
        Args:
            learning_rate (float): Tasa de aprendizaje
            weight_decay (float): Regularización L2
            optimizer_type (str): Tipo de optimizador ('adam', 'sgd', 'rmsprop')
            scheduler_type (Optional[str]): Tipo de scheduler ('step', 'cosine', None)
            scheduler_params (Optional[Dict]): Parámetros del scheduler
        """
        # Configurar optimizador
        if optimizer_type.lower() == 'adam':
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        elif optimizer_type.lower() == 'sgd':
            self.optimizer = optim.SGD(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay,
                momentum=0.9
            )
        elif optimizer_type.lower() == 'rmsprop':
            self.optimizer = optim.RMSprop(
                self.model.parameters(), 
                lr=learning_rate, 
                weight_decay=weight_decay
            )
        else:
            raise ValueError(f"Optimizador no soportado: {optimizer_type}")
        
        # Configurar scheduler
        if scheduler_type:
            if scheduler_params is None:
                scheduler_params = {}
            
            if scheduler_type.lower() == 'step':
                self.scheduler = optim.lr_scheduler.StepLR(
                    self.optimizer, 
                    step_size=scheduler_params.get('step_size', 10),
                    gamma=scheduler_params.get('gamma', 0.1)
                )
            elif scheduler_type.lower() == 'cosine':
                self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                    self.optimizer,
                    T_max=scheduler_params.get('T_max', 50)
                )
            else:
                logger.warning(f"Scheduler no reconocido: {scheduler_type}")
                self.scheduler = None
        
        logger.info(f"Configuración de entrenamiento:")
        logger.info(f"  Optimizador: {optimizer_type}")
        logger.info(f"  Learning rate: {learning_rate}")
        logger.info(f"  Weight decay: {weight_decay}")
        logger.info(f"  Scheduler: {scheduler_type}")
    
    def create_data_loaders(self, 
                           X_train: np.ndarray, y_train: np.ndarray,
                           X_val: np.ndarray, y_val: np.ndarray,
                           batch_size: int = 32,
                           shuffle: bool = True,
                           num_workers: int = 0) -> Tuple[DataLoader, DataLoader]:
        """
        Crea DataLoaders para entrenamiento y validación.
        
        Args:
            X_train (np.ndarray): Datos de entrenamiento
            y_train (np.ndarray): Etiquetas de entrenamiento
            X_val (np.ndarray): Datos de validación
            y_val (np.ndarray): Etiquetas de validación
            batch_size (int): Tamaño del batch
            shuffle (bool): Si mezclar los datos
            num_workers (int): Número de workers para carga de datos
            
        Returns:
            Tuple[DataLoader, DataLoader]: DataLoaders de entrenamiento y validación
        """
        # Convertir a tensores de PyTorch
        X_train_tensor = torch.FloatTensor(X_train)
        y_train_tensor = torch.LongTensor(y_train)
        X_val_tensor = torch.FloatTensor(X_val)
        y_val_tensor = torch.LongTensor(y_val)
        
        # Crear datasets
        train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
        val_dataset = TensorDataset(X_val_tensor, y_val_tensor)
        
        # Crear DataLoaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=shuffle,
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=num_workers,
            pin_memory=True if self.device == 'cuda' else False
        )
        
        logger.info(f"DataLoaders creados:")
        logger.info(f"  Entrenamiento: {len(train_loader)} batches")
        logger.info(f"  Validación: {len(val_loader)} batches")
        logger.info(f"  Tamaño de batch: {batch_size}")
        
        return train_loader, val_loader
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """
        Entrena el modelo por una época.
        
        Args:
            train_loader (DataLoader): DataLoader de entrenamiento
            
        Returns:
            Tuple[float, float]: Loss promedio y accuracy de la época
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        progress_bar = tqdm(train_loader, desc="Entrenamiento")
        
        for batch_idx, (data, target) in enumerate(progress_bar):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            
            # Backward pass
            loss.backward()
            self.optimizer.step()
            
            # Estadísticas
            total_loss += loss.item()
            pred = output.argmax(dim=1, keepdim=True)
            correct += pred.eq(target.view_as(pred)).sum().item()
            total += target.size(0)
            
            # Actualizar barra de progreso
            progress_bar.set_postfix({
                'Loss': f'{loss.item():.4f}',
                'Acc': f'{100. * correct / total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def validate_epoch(self, val_loader: DataLoader) -> Tuple[float, float]:
        """
        Valida el modelo por una época.
        
        Args:
            val_loader (DataLoader): DataLoader de validación
            
        Returns:
            Tuple[float, float]: Loss promedio y accuracy de validación
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc="Validación"):
                data, target = data.to(self.device), target.to(self.device)
                
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1, keepdim=True)
                correct += pred.eq(target.view_as(pred)).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        
        return avg_loss, accuracy
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 50,
              early_stopping_patience: int = 10,
              save_best_model: bool = True,
              model_name: str = None) -> Dict:
        """
        Entrena el modelo completo.
        
        Args:
            train_loader (DataLoader): DataLoader de entrenamiento
            val_loader (DataLoader): DataLoader de validación
            epochs (int): Número de épocas
            early_stopping_patience (int): Paciencia para early stopping
            save_best_model (bool): Si guardar el mejor modelo
            model_name (str): Nombre del modelo para guardar
            
        Returns:
            Dict: Historia del entrenamiento
        """
        logger.info(f"Iniciando entrenamiento por {epochs} épocas...")
        
        best_val_acc = 0.0
        patience_counter = 0
        
        if model_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            model_name = f"spectrum_sensing_model_{timestamp}"
        
        for epoch in range(epochs):
            logger.info(f"\nÉpoca {epoch + 1}/{epochs}")
            
            # Entrenar
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validar
            val_loss, val_acc = self.validate_epoch(val_loader)
            
            # Guardar métricas
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            # Actualizar scheduler
            if self.scheduler:
                self.scheduler.step()
            
            # Logging
            logger.info(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%")
            logger.info(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
            
            # Early stopping y guardar mejor modelo
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                
                if save_best_model:
                    model_path = os.path.join(self.model_save_dir, f"{model_name}_best.pth")
                    self.save_model(model_path, epoch, val_acc)
                    logger.info(f"Mejor modelo guardado: {model_path}")
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= early_stopping_patience:
                logger.info(f"Early stopping activado después de {patience_counter} épocas sin mejora")
                break
        
        # Guardar modelo final
        final_model_path = os.path.join(self.model_save_dir, f"{model_name}_final.pth")
        self.save_model(final_model_path, epochs, val_acc)
        
        # Generar gráficos de entrenamiento
        self.plot_training_history(model_name)
        
        # Crear resumen del entrenamiento
        training_summary = {
            'model_name': model_name,
            'epochs_trained': epoch + 1,
            'best_val_accuracy': best_val_acc,
            'final_train_loss': train_loss,
            'final_val_loss': val_loss,
            'final_train_acc': train_acc,
            'final_val_acc': val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }
        
        # Guardar resumen
        summary_path = os.path.join(self.model_save_dir, f"{model_name}_training_summary.json")
        with open(summary_path, 'w') as f:
            json.dump(training_summary, f, indent=2)
        
        logger.info(f"Entrenamiento completado!")
        logger.info(f"Mejor accuracy de validación: {best_val_acc:.2f}%")
        
        return training_summary
    
    def save_model(self, path: str, epoch: int, val_acc: float) -> None:
        """
        Guarda el modelo y sus metadatos.
        
        Args:
            path (str): Ruta donde guardar el modelo
            epoch (int): Época actual
            val_acc (float): Accuracy de validación
        """
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict() if self.scheduler else None,
            'val_accuracy': val_acc,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies,
        }, path)
    
    def load_model(self, path: str) -> Dict:
        """
        Carga un modelo guardado.
        
        Args:
            path (str): Ruta del modelo guardado
            
        Returns:
            Dict: Metadatos del modelo cargado
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if self.optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if self.scheduler and checkpoint.get('scheduler_state_dict'):
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        # Restaurar métricas
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_accuracies = checkpoint.get('train_accuracies', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        
        logger.info(f"Modelo cargado desde: {path}")
        logger.info(f"Época: {checkpoint['epoch']}, Val Acc: {checkpoint['val_accuracy']:.2f}%")
        
        return checkpoint
    
    def plot_training_history(self, model_name: str) -> None:
        """
        Genera gráficos de la historia de entrenamiento.
        
        Args:
            model_name (str): Nombre del modelo para los archivos
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        epochs = range(1, len(self.train_losses) + 1)
        
        # Gráfico de pérdida
        ax1.plot(epochs, self.train_losses, 'b-', label='Entrenamiento')
        ax1.plot(epochs, self.val_losses, 'r-', label='Validación')
        ax1.set_title('Pérdida durante el entrenamiento')
        ax1.set_xlabel('Época')
        ax1.set_ylabel('Pérdida')
        ax1.legend()
        ax1.grid(True)
        
        # Gráfico de accuracy
        ax2.plot(epochs, self.train_accuracies, 'b-', label='Entrenamiento')
        ax2.plot(epochs, self.val_accuracies, 'r-', label='Validación')
        ax2.set_title('Accuracy durante el entrenamiento')
        ax2.set_xlabel('Época')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        
        # Guardar gráfico
        plot_path = os.path.join(self.plot_save_dir, f"{model_name}_training_history.png")
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"Gráfico de entrenamiento guardado: {plot_path}")


def train_spectrum_sensing_model(X_train: np.ndarray, y_train: np.ndarray,
                                X_val: np.ndarray, y_val: np.ndarray,
                                model: nn.Module,
                                config: Dict = None) -> SpectrumSensingTrainer:
    """
    Función de conveniencia para entrenar un modelo de spectrum sensing.
    
    Args:
        X_train (np.ndarray): Datos de entrenamiento
        y_train (np.ndarray): Etiquetas de entrenamiento
        X_val (np.ndarray): Datos de validación
        y_val (np.ndarray): Etiquetas de validación
        model (nn.Module): Modelo a entrenar
        config (Dict): Configuración de entrenamiento
        
    Returns:
        SpectrumSensingTrainer: Entrenador con modelo entrenado
    """
    # Configuración por defecto
    default_config = {
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'weight_decay': 1e-4,
        'optimizer_type': 'adam',
        'scheduler_type': 'step',
        'scheduler_params': {'step_size': 15, 'gamma': 0.1},
        'early_stopping_patience': 10,
        'model_name': None
    }
    
    if config:
        default_config.update(config)
    
    # Crear entrenador
    trainer = SpectrumSensingTrainer(model)
    
    # Configurar entrenamiento
    trainer.setup_training(
        learning_rate=default_config['learning_rate'],
        weight_decay=default_config['weight_decay'],
        optimizer_type=default_config['optimizer_type'],
        scheduler_type=default_config['scheduler_type'],
        scheduler_params=default_config['scheduler_params']
    )
    
    # Crear DataLoaders
    train_loader, val_loader = trainer.create_data_loaders(
        X_train, y_train, X_val, y_val,
        batch_size=default_config['batch_size']
    )
    
    # Entrenar
    training_summary = trainer.train(
        train_loader, val_loader,
        epochs=default_config['epochs'],
        early_stopping_patience=default_config['early_stopping_patience'],
        model_name=default_config['model_name']
    )
    
    return trainer


if __name__ == "__main__":
    # Ejemplo de uso con datos sintéticos
    from model import create_model
    
    logger.info("Ejecutando ejemplo de entrenamiento...")
    
    # Crear datos sintéticos para prueba
    batch_size = 16
    channels = 1
    height = 64
    width = 64
    num_samples = 200
    
    # Generar datos sintéticos
    X_train = np.random.randn(num_samples, channels, height, width).astype(np.float32)
    y_train = np.random.randint(0, 2, num_samples)
    
    X_val = np.random.randn(num_samples//4, channels, height, width).astype(np.float32)
    y_val = np.random.randint(0, 2, num_samples//4)
    
    # Crear modelo
    model = create_model("simple", (channels, height, width), num_classes=2)
    
    # Configuración de entrenamiento
    config = {
        'batch_size': batch_size,
        'epochs': 5,  # Pocas épocas para el ejemplo
        'learning_rate': 0.001,
        'model_name': 'test_model'
    }
    
    # Entrenar
    trainer = train_spectrum_sensing_model(X_train, y_train, X_val, y_val, model, config)
    
    print("Ejemplo de entrenamiento completado exitosamente!")