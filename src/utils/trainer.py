from dataclasses import dataclass, field
from typing import Optional, Callable, Dict, Any, List
import time
import torch


@dataclass
class TrainingSettings:
    """Dataclass containing all training configuration settings."""
    learning_rate: float
    n_epochs: int
    model_dir: Optional[str] = None
    device: Optional[str] = None  # None means auto-detect
    save_best: bool = True
    save_every: Optional[int] = None
    log_interval: int = 10
    early_stopping_patience: Optional[int] = None


class Trainer:
    """A general-purpose trainer class that works with any PyTorch model, optimizer, and loss function."""
  
    def __init__(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable,
        train_loader: torch.utils.data.DataLoader,
        test_loader: torch.utils.data.DataLoader,
        settings: TrainingSettings,
        model_save_path: Optional[str] = None,
        custom_forward: Optional[Callable] = None,
        custom_predict_fn: Optional[Callable] = None,
        callbacks: Optional[List[Callable]] = None,
    ):
        """
        Initialize the Trainer.
        
        Args:
            model: PyTorch model to train.
            optimizer: PyTorch optimizer.
            loss_fn: Loss function that takes (output, target) and returns loss.
            train_loader: DataLoader for training data.
            test_loader: DataLoader for test/validation data.
            settings: TrainingSettings dataclass with training configuration.
            model_save_path: Optional path to save the best model. 
                             Defaults to settings.model_dir if provided.
            custom_forward: Optional function(model, batch) -> (output, target) 
                           for models with non-standard forward signatures.
            custom_predict_fn: Optional function(output) -> predictions for custom prediction logic.
            callbacks: Optional list of callback functions(epoch, metrics) called after each epoch.
        """
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.train_loader = train_loader
        self.test_loader = test_loader
        self.settings = settings
        self.model_save_path = model_save_path or settings.model_dir
        self.custom_forward = custom_forward
        self.custom_predict_fn = custom_predict_fn
        self.callbacks = callbacks or []
        
        # Set device
        if settings.device:
            self.device = torch.device(settings.device)
        else:
            self.device = torch.device(
                "mps" if torch.backends.mps.is_available()
                else "cuda" if torch.cuda.is_available()
                else "cpu"
            )
        self.model.to(self.device)
        
        # Track best model
        self.best_test_acc = 0.0
        self.patience_counter = 0


        
        
    def _forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run forward pass through the model."""
        if self.custom_forward is not None:
            return self.custom_forward(self.model, batch)
        
        # print(f"Batch type: {type(batch)}, Batch length: {len(batch)}, Batch: {batch}")
        
        # Check batch tuple structure
        if isinstance(batch, (list, tuple)) and len(batch) == 2:
            data, target = batch
            data, target = data.to(self.device), target.to(self.device)
            # print(f"Found {len(data)} input datas and 1 target in the batch.")
            # print(f"Data: {data}, Label: {target}")
            output = self.model(data)
        elif isinstance(batch, (list, tuple)) and len(batch) > 2:
            target = batch[-1]
            target = target.to(self.device)
            data = batch[:-1]
            data = [d.to(self.device) for d in data]
            # print(f"Found {len(data)} input datas and 1 target in the batch.")
            # print(f"Data: {data}, Label: {target}")
            output = self.model(*data)
        return output, target
    
    def _get_predictions(self, output):
        """Extract predictions from model output."""
        if self.custom_predict_fn is not None:
            return self.custom_predict_fn(output)
        return output.argmax(dim=1)
    
    def train_epoch(self, epoch):
        """Train for one epoch."""
        self.model.train()
        correct = 0
        total = 0
        total_batches = len(self.train_loader)
        epoch_start_time = time.time()
        
        for batch_idx, batch in enumerate(self.train_loader):
            self.optimizer.zero_grad()
            # print(f"batch: {batch}")
            output, target = self._forward(batch)
            
            loss = self.loss_fn(output, target)
            loss.backward()
            self.optimizer.step()
            
            preds = self._get_predictions(output)
            correct += (preds == target).sum().item()
            total += target.size(0)
            
            # Show train progress
            current_train_acc = (correct / total) * 100.0 if total > 0 else 0.0
            elapsed = time.time() - epoch_start_time
            self._print_progress(
                epoch, batch_idx + 1, total_batches, 
                current_train_acc, self.settings.learning_rate, 
                None, elapsed
            )
        
        epoch_time = time.time() - epoch_start_time
        final_train_acc = (correct / total) * 100.0 if total > 0 else 0.0
        return final_train_acc, epoch_time, loss.item()
    
    def test(self):
        """Evaluate model on test/validation set."""
        self.model.eval()
        correct = 0
        total = 0
        test_loss = 0.0
        
        with torch.no_grad():
            for index, batch in enumerate(self.test_loader):
                output, target = self._forward(batch)
                test_loss += self.loss_fn(output, target).item()
                preds = self._get_predictions(output)
                correct += (preds == target).sum().item()
                total += target.size(0)
                if index == 0:
                    print(f"Test batch {index}: output={output}, target={target}, preds={preds}")
        
        avg_loss = test_loss / len(self.test_loader) if len(self.test_loader) > 0 else 0.0
        test_acc = (correct / total) * 100.0 if total > 0 else 0.0
        return test_acc, avg_loss
    
    def _print_progress(self, epoch, batch, total_batches, train_acc, lr, test_acc=None, time_taken=None):
        """Print training progress bar."""
        width = 20
        filled = int(width * batch / total_batches) if total_batches > 0 else 0
        bar = '=' * filled + ' ' * (width - filled)
        
        test_acc_str = f"{test_acc:.2f}%" if test_acc is not None else "N/A"
        time_str = f"{time_taken:.1f}s" if time_taken is not None else "N/A"
        train_acc_str = f"{train_acc:.2f}%"
        
        msg = (f"Epoch {epoch:2d}/{self.settings.n_epochs:2d} | [{bar}] "
               f"{int(100 * batch / total_batches if total_batches > 0 else 0):3d}% | "
               f"Train Acc: {train_acc_str:>7} | LR: {lr:.5f} | "
               f"Test Acc: {test_acc_str:>7} | Time: {time_str:>6}")
        print(f"\r{msg}", end="", flush=True)
    
    def _save_model(self, path):
        """Save model state dict to file."""
        if path is None:
            return
        print(f"\nSaving model to: {path}...")
        torch.save(self.model.state_dict(), path)
        print(f"\nSaved model to: {path}")
    
    def train(self) -> Dict[str, List[Any]]:
        """
        Main training loop.
        
        Returns:
            Dictionary containing training history with keys:
            - 'train_acc': list of training accuracies per epoch
            - 'test_acc': list of test accuracies per epoch
            - 'train_loss': list of training losses per epoch
            - 'test_loss': list of test losses per epoch
            - 'epoch_times': list of epoch durations
        """
        history = {
            'train_acc': [],
            'test_acc': [],
            'train_loss': [],
            'test_loss': [],
            'epoch_times': [],
        }
        
        print(f"\nTraining on device: {self.device}")
        print(f"Model: {self.model.__class__.__name__}")
        print(f"Optimizer: {self.optimizer.__class__.__name__}")
        print(f"Loss function: {self.loss_fn.__class__.__name__}")
        print("=" * 80)
        
        for epoch in range(1, self.settings.n_epochs + 1):
            train_acc, epoch_time, train_loss = self.train_epoch(epoch)
            test_acc, test_loss = self.test()
            
            # Store history
            history['train_acc'].append(train_acc)
            history['test_acc'].append(test_acc)
            history['train_loss'].append(train_loss)
            history['test_loss'].append(test_loss)
            history['epoch_times'].append(epoch_time)
            
            # Reprint finalized epoch progress
            total_b = len(self.train_loader)
            self._print_progress(epoch, total_b, total_b, train_acc, 
                                self.settings.learning_rate, test_acc, epoch_time)
            print()
            
            # Save best model
            if self.settings.save_best and test_acc > self.best_test_acc:
                self.best_test_acc = test_acc
                self._save_model(self.model_save_path)
                self.patience_counter = 0
            else:
                self.patience_counter += 1
            
            # Periodic save
            if self.settings.save_every and epoch % self.settings.save_every == 0:
                periodic_path = None
                if self.model_save_path:
                    import os
                    base, ext = os.path.splitext(self.model_save_path)
                    periodic_path = f"{base}_epoch{epoch}{ext}"
                self._save_model(periodic_path)
            
            # Callbacks
            metrics = {
                'epoch': epoch,
                'train_acc': train_acc,
                'test_acc': test_acc,
                'train_loss': train_loss,
                'test_loss': test_loss,
                'epoch_time': epoch_time,
            }
            for callback in self.callbacks:
                callback(epoch, metrics)
            
            # Early stopping
            if (self.settings.early_stopping_patience and 
                self.patience_counter >= self.settings.early_stopping_patience):
                print(f"\nEarly stopping triggered after {epoch} epochs.")
                print(f"Best test accuracy: {self.best_test_acc:.2f}%")
                break
        
        print("=" * 80)
        print(f"Training complete!")
        print(f"Best test accuracy: {self.best_test_acc:.2f}%")
        
        return history