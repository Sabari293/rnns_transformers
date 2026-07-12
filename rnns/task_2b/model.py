import torch
import torch.nn as nn
import math

# NOTE: Feel free to create more classes and functions if you like. 
class RNNCell(nn.Module):
    def __init__(self, W,U_b,V_c):
        super().__init__()
        
        self.W=W
        self.U_b=U_b
        self.V_c=V_c

    def forward(self, x, hidden_prev):
        """
        Processes a single time step.
        x: (B, input_dim)
        hidden_prev: (B, hidden_dim)
        out: (B, hidden_dim)
        """
        hidden = (self.W(hidden_prev) + self.U_b(x))
        out = self.V_c(hidden)
        return hidden, out

class RNNModel(nn.Module):
    def __init__(self, K, d_model=64, num_layers=2):
        super().__init__()
        self.d_model = d_model
        self.num_layers = num_layers
        self.K=K
        self.W = nn.Linear(d_model, d_model, bias=False)
        self.U_b = nn.Linear(d_model, d_model, bias=True)
        self.V_c = nn.Linear(d_model, d_model, bias=True)
        # TODO: Define the parameters and the vocabulary sizes as you like
        # self.input_vocab = 
        # self.output_vocab = 
        self.input_vocab = 10
        self.output_vocab = 225 # here you can assume the output vocab size to 225 (max possible sum + padding)

        self.embedding = nn.Embedding(self.input_vocab, d_model)

        self.layers1 = nn.ModuleList([
            RNNCell(self.W,self.U_b,self.V_c)
            for _ in range(num_layers)
        ])
        self.layers2 = nn.ModuleList([
            RNNCell(self.W,self.U_b,self.V_c)
            for _ in range(num_layers)
        ])


        self.fc = nn.Linear(d_model,self.output_vocab)#2

    def forward(self, x):
        """
        x: (B, T) -> Integer tokens
        returns: 
        logits of shape (B, output_vocab) [note: do not apply softmax, since that is handled by the loss function internally]
        """    
        B, T = x.shape
        
        # 1. Embed tokens: (B, T) -> (B, T, d_model)
        k=torch.tensor([self.K]).to(x.device)
        k=self.embedding(k)
        x = self.embedding(x)
        x=x+k
        # 3. Manual Recurrence Loop (Sequential processing)
        for i in range(self.num_layers):
            out1 = []
            out2=[]

            # 2. Initialize hidden state with zeros
            h_t = torch.zeros(B, self.d_model).to(x.device)
            
            for t in range(T):
                x_t = x[:,  t,:] # Current input token: (B, d_model)
                h_t, o_t = self.layers1[i](x_t, h_t)
                out1.append(o_t)
            for t in range(T):
                x_t = x[:,  T-t-1,:] # Current input token: (B, d_model)
                h_t, o_t = self.layers2[i](x_t, h_t)
                out2.append(o_t)
            out3=[]
            for i in range(T):
                out3.append(out2[T-1-i])
            out2=torch.stack(out3,dim=1)
            out1 = torch.stack(out1, dim=1)
            x=out1+out2

        # 5. Project to output vocab: (B, T, 451)
        
        x=self.fc(x)
        return x    
        raise NotImplementedError("This function is incomplete")
