"""
This Module contains Code for a Single MLP 
The goal is to get a ground truth for comparision 
"""



import time

import torch
import torch.nn as nn
import torch.optim as optim

"""
We are going to have a MLP of 16 + 1( Classification ) layers 
Each layers a is going to take 128 input features and return 128 features 
Each layers is followed by a ReLU activation 
The Classification Layers takesn 128 input features and project it to 2 Output features

We are going to use Cross Entropy Loss and Adam Optimizer
Total Number of Training steps is 50

Total Parameters = 

"""

# Hyperparameters
BATCH_SIZE = 32
HIDDEN_DIM = 128
TOTAL_LAYERS = 16
STEPS = 50


class Monolith(nn.Module):
    def __init__(self, dim , depth):
        super().__init__()
        layers = []
        for _ in range(depth):
            layers.append(nn.Linear(in_features= dim, out_features=dim))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(in_features=dim, out_features= 2)) 
        self.net = nn.Sequential(*layers)
        self.loss_fn = nn.CrossEntropyLoss()
        
    def forward(self, inputs, targets):
        logits = self.net(inputs)
        loss = self.loss_fn(logits, targets)
        return loss
    
    
torch.manual_seed(42)

model = Monolith(dim= HIDDEN_DIM, depth=TOTAL_LAYERS)

optimizer = optim.Adam(params=model.parameters(), lr = 0.001)

fixed_inputs = torch.randn(BATCH_SIZE, HIDDEN_DIM)
fixed_targets = torch.randint(0, 2, (BATCH_SIZE,))


print(f"+++++++++++++++++++++++++++ Training Monolith (Ground Truth) +++++++++++++++++++++++++++")

start_time = time.time()
model.train()
for step in range(STEPS):
    optimizer.zero_grad()
    loss = model(fixed_inputs, fixed_targets)
    loss.backward()
    optimizer.step()
    if step % 5 == 0:
        print(f"Step: {step} | Loss: {loss:.4f}")
    
duration = time.time() - start_time
print(f"Final Loss: {loss.item():.6f} | Total Time: {duration:.4f}s")
    
    
    
# Output: 
# +++++++++++++++++++++++++++ Training Monolith (Ground Truth) +++++++++++++++++++++++++++
# Step: 0 | Loss: 0.6988
# Step: 5 | Loss: 0.6839
# Step: 10 | Loss: 0.6753
# Step: 15 | Loss: 0.6696
# Step: 20 | Loss: 0.5181
# Step: 25 | Loss: 0.3544
# Step: 30 | Loss: 0.2974
# Step: 35 | Loss: 0.2742
# Step: 40 | Loss: 0.2586
# Step: 45 | Loss: 0.2436
# Final Loss: 0.231414 | Total Time: 0.1435s