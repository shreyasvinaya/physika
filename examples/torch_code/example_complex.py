import torch
import torch.nn as nn
import torch.optim as optim
from physika.runtime import DEVICE

from physika.runtime import print
from physika.runtime import compute_grad

# === Functions ===
def magnitude(z):
    return torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z)))

def f(x):
    return torch.abs((x ** 2) if isinstance((x ** 2), torch.Tensor) else torch.tensor(float((x ** 2))))

# === Classes ===
class A(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.x = nn.Parameter(torch.as_tensor(x))
        self.learnable_params = list(self.parameters())

    def f(self, y):
        this = self
        y = torch.as_tensor(y, device=DEVICE).to(torch.get_default_dtype())
        return torch.abs((self.x ** y) if isinstance((self.x ** y), torch.Tensor) else torch.tensor(float((self.x ** y))))

    def forward(self, y):
        this = self
        y = torch.as_tensor(y, device=DEVICE).to(torch.get_default_dtype())
        f_value = self.f(y)
        return compute_grad(f_value, self.x)

# === Program ===
x = torch.tensor((3 + 1j), dtype=torch.tensor(1j).dtype)
y = torch.tensor((5 + 3j), dtype=torch.tensor(1j).dtype)
print(x)
print(y)
complex_add = torch.tensor((x + y), dtype=torch.tensor(1j).dtype)
print(complex_add)
print((x - y))
complex_mul = torch.tensor((x * y), dtype=torch.tensor(1j).dtype)
print(complex_mul)
print(magnitude(x))
array_imag = torch.tensor([1j, 2j, 3j], dtype=torch.tensor(1j).dtype)
array_complex = torch.stack([torch.as_tensor((1 + 9j), dtype=torch.tensor(1j).dtype), torch.as_tensor((7 + 2j), dtype=torch.tensor(1j).dtype), torch.as_tensor((3 + 5j), dtype=torch.tensor(1j).dtype)])
nested_complex = torch.tensor([[(1 + 2j), (3 + 4j)], [(4 + 9j), (7 + 2j)]], dtype=torch.tensor(1j).dtype)
print(array_imag)
print(array_complex)
print(nested_complex)
scalar_x = torch.tensor((1 + 3j), dtype=torch.tensor(1j).dtype)
scalar_grad = compute_grad(f, scalar_x)
print(scalar_grad)
z = torch.as_tensor(torch.stack([torch.as_tensor((1 + 2j), dtype=torch.tensor(1j).dtype), torch.as_tensor((3 + 1j), dtype=torch.tensor(1j).dtype)])).requires_grad_(True).to(DEVICE)
loss = torch.sum((torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z))) * torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z)))) if isinstance((torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z))) * torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z)))), torch.Tensor) else torch.tensor(float((torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z))) * torch.abs(z if isinstance(z, torch.Tensor) else torch.tensor(float(z)))))))
tensor_grad = compute_grad(loss, z)
print(tensor_grad)
objA = A((1 + 2j)).to(DEVICE)
class_grad = objA(2)
print(class_grad)