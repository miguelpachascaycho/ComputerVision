import torch
import sys

print("=== VERIFICACIÓN DETALLADA DE CUDA ===")
print(f"Python version: {sys.version}")
print(f"PyTorch version: {torch.__version__}")

# Verificar CUDA
cuda_available = torch.cuda.is_available()
print(f"CUDA disponible: {cuda_available}")

if cuda_available:
    print(f"CUDA version: {torch.version.cuda}")
    print(f"cuDNN version: {torch.backends.cudnn.version()}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"  Memoria total: {torch.cuda.get_device_properties(i).total_memory / 1024**3:.1f} GB")
    print("✅ CUDA FUNCIONANDO - Usando GPU")
else:
    print("❌ CUDA NO DISPONIBLE - Usando CPU")
    print("Posibles razones:")
    print("1. PyTorch instalado sin soporte CUDA")
    print("2. Drivers NVIDIA no actualizados")
    print("3. CUDA Toolkit no instalado")
    print("4. Versión CUDA incompatible")

print("=" * 50)