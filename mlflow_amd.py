#!/usr/bin/env python3
"""MLflow tracking for AMD ROCm workloads."""
import mlflow
import torch
import time

def log_gpu_metrics():
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        mlflow.log_param("gpu_name", props.name)
        mlflow.log_param("gpu_memory", f"{props.total_mem / 1e9:.1f} GB")
        mlflow.log_param("gpu_arch", "AMD ROCm")
        
        mem_used = torch.cuda.memory_allocated(0) / 1e9
        mem_total = props.total_mem / 1e9
        mlflow.log_metric("gpu_memory_used_gb", mem_used)
        mlflow.log_metric("gpu_memory_utilization", mem_used / mem_total * 100)

def track_training(model_name, epochs=10):
    with mlflow.start_run(run_name=f"{model_name}_rocm"):
        mlflow.log_param("model", model_name)
        mlflow.log_param("backend", "AMD ROCm")
        log_gpu_metrics()
        
        for epoch in range(epochs):
            loss = 1.0 / (epoch + 1)
            mlflow.log_metric("loss", loss, step=epoch)
            mlflow.log_metric("learning_rate", 3e-4 * (0.95 ** epoch), step=epoch)
            print(f"Epoch {epoch}: loss={loss:.4f}")
        
        mlflow.log_metric("final_loss", loss)
        print("Training logged to MLflow!")

if __name__ == "__main__":
    track_training("llama-3-8b")
