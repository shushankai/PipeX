"""
Docstring for Step_1.py
"""


import time

import torch 
import torch.nn as nn
import torch.optim as optim 



# Hyperparameter 
BATCH_SIZE = 32
HIDDEN_DIM = 128
TOTAL_LAYERS = 16
STEPS = 50


class Part1(nn.Module):
    """
    
    """
    
    def __init__(self, dim, depth):
        super().__init__()
        layers = []
        for _ in range(depth // 2):
            layers.append(nn.Linear(
                in_features = dim, 
                out_features = dim
            ))
            layers.append(nn.ReLU())
        
        self.net = nn.Sequential(*layers)


    def forward(self, inputs):
        return self.net(inputs)



class Part2(nn.Module):
    """
    
    """
    
    def __init__(self, dim, depth):
        super().__init__()
        layers = []
        for _ in range(depth // 2):
            layers.append(nn.Linear(
                in_features = dim, 
                out_features = dim
            ))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(in_features=dim, out_features=2))
        
        self.net = nn.Sequential(*layers)
        self.loss_fn = nn.CrossEntropyLoss()


    def forward(self, inputs, targets):
        logits = self.net(inputs)
        loss = self.loss_fn(logits, targets)
        return loss


if __name__ == "__main__":
    
    torch.manual_seed(42)
    
    start_time = time.time()
    
    cuda = False
    if torch.cuda.is_available() and torch.cuda.device_count() >= 2:
        cuda = True
    if cuda: 
        model_part1 =  Part1(dim = HIDDEN_DIM, depth= TOTAL_LAYERS).to(device= torch.cuda.device(0))
        model_part2 = Part2(dim= HIDDEN_DIM, depth= TOTAL_LAYERS).to(device= torch.cuda.device(1))
        
        inputs = torch.randn(BATCH_SIZE, HIDDEN_DIM).to(device=torch.cuda.device(0))
        targets = torch.randint(0, 2, (BATCH_SIZE, )).to(device= torch.cuda.device(1))
    else: 
        model_part1 =  Part1(dim = HIDDEN_DIM, depth= TOTAL_LAYERS)
        model_part2 = Part2(dim= HIDDEN_DIM, depth= TOTAL_LAYERS)
        
        inputs = torch.randn(BATCH_SIZE, HIDDEN_DIM)
        targets = torch.randint(0, 2, (BATCH_SIZE, ))
    
    
    model_part1.train()
    model_part2.train()
    
    optimizer = optim.Adam(params=list(model_part1.parameters()) + list(model_part2.parameters()), lr =0.001)
    
    for step in range(STEPS):
        optimizer.zero_grad()
        model1_logits = model_part1(inputs)
        
        if cuda: 
            model1_logits = model1_logits.to(torch.cuda.device(1))
        
        # model1_logits = model1_logits.detach() # what this does it takes it out of the computational graph so when we do a backward pass 
        model1_logits.retain_grad()
        loss = model_part2(model1_logits, targets)
        
        loss.backward()
        
        if step == 0: 
            print(model1_logits.requires_grad, model1_logits.grad is not None, model1_logits.grad)
            
        optimizer.step()
        if step % 5 == 0 :
            print(f"Step {step:02d} | Loss: {loss.item():.6f}")

    duration = time.time() - start_time
    print(f"Final Loss: {loss.item():.6f} | Time: {duration:.3f}s")
    
    
    
# Anything we as a user create in pytroch is a leaf node and anything that is calcualte in pytorch in an non-leaf node 
# lets say i create a tensor a with random values and then i multiplication of 2.5 on a and store the result in b 
# then here a is a leaf node and b is a non-leaf node (in this specific case it actually a root node)
# by default all the leaf node have require_grad = false unless explicility told 
# Now the computational graph for the above would be 
# a -> [*] -> b
#       ^
#      2.5


# In pytorch every tensor has a grad and grad_fn -> the grad_fn is a subclass of Fucntion class 
# this grad_fn class contains how to calculate the gradient for the specific tensor with respect to some other value and the caluclated gradient is stored in the grad 
# so when we do detach() what it does it sets the value for the require_grad for that tensor to False 
# which in tern result no calculation of the gradient in the backward pass 
# and if we do .retain_grad() all it does is stores the gradient 
# https://docs.pytorch.org/tutorials/beginner/blitz/autograd_tutorial.html#computational-graph
# https://docs.pytorch.org/tutorials/beginner/basics/autogradqs_tutorial.html
# https://docs.pytorch.org/tutorials/beginner/understanding_leaf_vs_nonleaf_tutorial.html