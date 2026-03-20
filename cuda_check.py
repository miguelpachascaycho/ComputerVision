import torch

print("=== VERIFICACIÓN CUDA RÁPIDA ===")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA disponible: {torch.cuda.is_available()}")

if torch.cuda.is_available():
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU count: {torch.cuda.device_count()}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print("✅ CUDA FUNCIONANDO - Usando GPU")
else:
    print("❌ CUDA NO DISPONIBLE - Usando CPU")
print("=" * 50)